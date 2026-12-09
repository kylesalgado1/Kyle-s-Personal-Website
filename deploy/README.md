# Deploying to Cloudflare (Workers Static Assets + R2)

The repo root is the project root. `npm run build` writes `dist/` (code, textures, content images, three.js: 8.9 MiB);
the four GLB models live in a Cloudflare **R2** bucket (`kyle-site-assets`) and a tiny Worker (`deploy/worker.js`) serves
them at their original URLs (`/kylemodel/kylemodel.glb`, `/sunset-environment/sunset-environment.glb`, ...), byte for
byte, with Content-Length, ETag and conditional requests (always the whole file, never a 206: three.js's loader rejects one). The site code is unchanged. The domain root (`/`) serves the portfolio page directly (the Worker adds `<base href="/kylemodel/web/">` so every relative URL resolves as before; the address bar stays `kylesalgado.com`); `/kylemodel/web/` still works too. Local development is unchanged
(`npm run serve --prefix kylemodel` -> http://localhost:5180/kylemodel/web/).

Why R2: `*.glb` is gitignored (kept that way) and the desktop environment is 35.7 MiB, over Cloudflare's 25 MiB static-asset
limit. Models are uploaded unmodified: visual quality is exactly the GLB you generated.

## The two repeatable commands

```bash
npm run assets:sync   # models changed (or first time): upload new ones to R2, rewrite deploy/assets.json -> commit it
npm run deploy        # assets:sync, then build dist/, then wrangler deploy (needs `npx wrangler login` once)
```

`assets:sync` hashes each local GLB; its R2 key contains the hash (`glb/<sha256[0..16]>/<name>`), so a changed model is a
new object, unchanged ones are skipped, old deploys keep working, and a deploy can never mix a new site with an old
model. Nothing is deleted automatically. `npm run assets:verify` checks every file the manifest names is in R2.

## Automatic deploys from GitHub (`.github/workflows/deploy.yml`)

Every push to `main` builds and deploys (and **Actions -> Deploy to Cloudflare -> Run workflow** does it by hand). The
job installs, runs `assets:verify` (it refuses to deploy a manifest whose models are not in R2), builds and deploys.
Source changes therefore deploy by pushing; a model change is: `npm run assets:sync` locally, commit
`deploy/assets.json`, push.

One-time setup:
1. Cloudflare dashboard -> My Profile -> API Tokens -> Create Token -> **Edit Cloudflare Workers** template, then add
   permission **Account -> Workload Storage -> R2 Storage: Edit** (the job reads R2 to verify). Copy the token.
2. Your account id: dashboard -> Workers & Pages (right sidebar), or `npx wrangler whoami`.
3. Store both as repository secrets (the first command prompts for the value, so it never lands in your shell history):
   ```bash
   gh secret set CLOUDFLARE_API_TOKEN --repo kylesalgado1/Kyle-s-Personal-Website
   gh secret set CLOUDFLARE_ACCOUNT_ID --repo kylesalgado1/Kyle-s-Personal-Website
   ```

The workflow only runs for `main` (workflow files take effect once they are on the default branch): merge the working
branch to deploy.

## First-time setup from this machine

```bash
npm install
npx wrangler login
npx wrangler r2 bucket create kyle-site-assets
npm run deploy          # uploads the models, builds, deploys
git add deploy/assets.json && git commit -m "R2 model manifest" && git push
```

## Test it locally (production-like)

```bash
npm run preview         # local R2 simulator <- models, build, wrangler dev on http://127.0.0.1:8787/
npm run deploy:dry      # build + validate dist/ against Cloudflare's limits, no upload
```

After the first real deploy, check a model survived the edge byte for byte:
```bash
curl -s https://<your-domain>/sunset-environment/sunset-environment.glb | shasum -a 256   # sha256 is in deploy/assets.json
```

## What `npm run build` does (`deploy/build-dist.mjs`)

* Cleans and rebuilds `dist/`; only listed files are copied, at their repo-relative paths, byte for byte, so the page's
  `../node_modules/three/...`, `../textures/...` references resolve exactly as under `web/serve.mjs`.
* Ships: `kylemodel/web/` (HTML, JS, `hair_band.png`, `strands/`, and only the `content/` files `content.js` names),
  `kylemodel/textures/env_sky_light_equirect.png`, and the three.js modules the viewer's import graph reaches (crawled
  from the code, not hard-coded).
* Never ships: `serve.mjs` and its `/__capture` endpoint, Blender files, Python/node build tools, tests, READMEs,
  `previews/`, `build/`, `calibration/`, `reference/` (private photos), `_ws/`, `turntable/`, other `node_modules`, `.git`.
* Needs `deploy/assets.json`; if a model also exists on disk it must match the manifest (else: run `assets:sync`).
* Fails (non-zero exit, and `dist/` is deleted so nothing stale can be uploaded) on: a missing manifest, a stale model, a
  three.js that differs from `kylemodel/package-lock.json`, a runtime reference `dist/` + the manifest cannot satisfy, an
  asset over 25 MiB, a dev-only file in `dist/`.
* Prints a size table and a tree hash; the same inputs always give the same hash.

Cloudflare/CI install uses `npm ci --prefix kylemodel --omit=dev --ignore-scripts` (skips the Blender-pipeline tools). On
your own machine use plain `npm ci --prefix kylemodel` (or nothing if `kylemodel/node_modules` exists): `--omit=dev` would
delete the dev tools `npm run optimize` uses.

## Notes

* `_headers`: `nosniff` + a referrer policy. Caching is Cloudflare's default (revalidate by ETag), so a deploy is picked up
  at once and new JS never runs against an old model.
* `not_found_handling` is `none`: a missing file is a real 404 (the viewer falls back to the placeholder on one).
* `/kylemodel/web/index.html` and `/kylemodel/web/resume.html` redirect (307) to `/kylemodel/web/` and
  `/kylemodel/web/resume` (Cloudflare's clean-URL handling); both pages work.
* The viewer's `?capture` mode (a dev tool that POSTs screenshots to the dev server) stays in `main.js`; in production
  there is no endpoint, so it just reports a failed save.
* Custom domain: dashboard -> Workers & Pages -> the worker -> Settings -> Domains & Routes.
