# Kyle — 3D likeness (character only)

A real-time 3D model of Kyle built procedurally from one portrait photo: his face, expression, hair and the
dark-brown hoodie, rigged for the website. It breathes, blinks and moves its eyes; interactions come later
(`web/character.js` already exposes the hooks).

The build reads `reference/kyle-reference.png`, a lossless decode of the original photo `kyle-reference.webp`
(kept next to it; the build fails if the two stop holding the same pixels). Everything is local (Blender 5.3,
numpy, node); the photo never leaves the machine.

The character is **separate from the environment**: `kylemodel/` builds and ships only the character
(`kylemodel.glb`); the sunset environment stays in `../sunset-environment/` (maintained on its own). The viewer
loads it by URL and places Kyle where he stood in the photo.

Numbers below were measured on the build of 2026-11-29, after the user's rounds of 2026-11-28 (smoother ears and jaw,
visible and a little thicker eyelashes, slightly thinner lips, the hair around the ears and at the eye corners) and
2026-11-29 (eyes a little bigger, eyelashes thicker again, the hair behind and below Kyle's right ear: the left side of
the photo framing), and round 6 later that day (the eyes back to the photo's, as the user's crop of the photo shows
them; the eyelashes a little thicker again and dense, not separate; the straight hair edge at the top of Kyle's right
ear).

## Quick start

```bash
npm install                 # once (three, @gltf-transform, meshoptimizer, sharp)
npm run serve               # http://localhost:5180/kylemodel/web/
npm run build               # rebuild kylemodel.glb + kylemodel.blend (~85 s, needs Blender 5.3)
npm test                    # GLB contract tests (< 1 s)
```

| URL | What it shows |
| --- | --- |
| `/kylemodel/web/` | Saved Sunset color or Sunset pink on the first visit, with the photo camera, idle animation and pointer look-around |
| `?skytint=original`, `?skytint=golden` | Start with Sunset pink or Golden hour. The sky picker also accepts custom colors. |
| `?skytint=day`, `?skytint=cloudy` | Start in Day with full cloud cover. |
| `?skytint=clear` | Start in Day with a clear sky. |
| `?skytint=night`, `?skytint=black`, `?skytint=000000` | Start at night. Select Night or choose pure black in the Sunset palette for the same result. |
| `?noreal`, `?nodof` | Use the original scenery or turn off only the desktop background blur |
| `?noenv` | the character alone, lit by the same sky (the snapshot `textures/env_sky_light_equirect.png`) |
| `?inspect` | orbit around the head (with or without the environment) |
| `?capture=<name>` | a still at the photo framing (1086x1448, idle frozen), written to `previews/<name>.png` (names `[a-z0-9-]+`) |
| `?model=<url>`, `?env=<url>` | another character / environment GLB (an explicit `?model` never falls back to the placeholder) |
| `?breeze=<gain>`, `?nobreeze` | the light breeze in the hair and the hoodie's drawstrings (`web/breeze.js`; gain 0-3, default 1; never under `?capture`) |
| `?subjectsoften=<s>`, `?subjectveil=<v>` | the lens softness (default 0.25; the scenery keeps 0.8) and the share of its veiling glare (default 0) kept on Kyle |
| `?debug`, `?seed=<n>`, `?nolens`, `?nohaze`, `?alpha`, `?envdelay=<ms>`, `?modeldelay=<ms>` | see the header of `web/main.js` |
| `#menu`, `#portfolio`, `#experience`, `#education`, `#info` | open the portfolio menu / that section once loaded (see [Portfolio menu](#portfolio-menu)) |
| `?noui`, `?noglance` | no portfolio UI; Kyle does not glance at the hovered menu entry |

Loading: Kyle shows as soon as `kylemodel.glb` is in, lit by the sky snapshot on the `?noenv` backdrop; the
environment (37 MB) warms up in the background (shaders, textures, mesh buffers a few per frame), then his light is
rebuilt from it and it fades in over 1.2 s. If it fails, he stays under the sky snapshot (`envInfo.mode
'sky-fallback'`, a status note). `window.__kyle` has `ready`, `error`, `envState`, `step(dt)`, `render(cam)`,
`capture(name)`; a failed capture or load sets `captured = null` and `error`. Pixel ratio: up to 2 while the canvas
stays within 1.5 Mpx (phones), else down to 1.5.

While `kylemodel.glb` is missing, the live view shows `web/placeholder.glb` (a mannequin from
`tools/make_placeholder.py`, `npm run placeholder`) with a status note; a capture never falls back.

## Day, Sunset and Night

Sunset starts with Sunset pink, the top-left swatch. Picking a different preset or a custom color updates
the Sunset button and saves that choice in this browser. Its reset arrow restores Sunset pink and clears the saved
color. A `?skytint` link overrides the opening view without saving a new preference.

Select Day in the sky picker, then Clear or Cloudy. Both accept all
seven palette colors and custom colors. Changing weather keeps the color. The reset arrow restores the
natural sky for the current weather. Day remembers those choices until the page reloads. Even black
stays in daylight here. Select Night for moonlight.

Clear uses a high sun and a cloudless gradient that lightens toward the horizon. Cloudy uses a
continuous layer of moving clouds in `web/sky_anim.js`. The hills sample the broad shapes of that
same layer to cast soft, drifting shadows. To preview a combination from the console, use
`__kyle.skyTint.set({ weather: 'clear', color: 'lavender' })` or
`__kyle.skyTint.set({ weather: 'cloudy', color: '#db916d' })`.

The sun and moon directions in `web/sunset.js` drive the clouds, terrain and surface lighting. During loading,
`web/hills.js` tests the ridges towards both light sources. `web/neighborhood.js` stores their ground shadows
in two channels of one texture. `web/grass.js` plants one instanced mesh on the lot, with fewer blades on phones.
`web/neighborhood_lights.js` locates the streetlamp lenses in each GLB and groups connected window panes.
The light pattern stays fixed as the camera moves. All five lamps share one draw for scattering at night.

The sky picker animates the light levels, fog and sky together. The live materials apply the changing gains
when sampling the existing light probes. `web/portrait_light.js` also compensates for the overlapping photo
projection under the bangs on the original model. This correction uses the head and hair shell UVs and leaves
the source textures intact. Other models keep their own textures and receive the same ambient and moon lighting.

For a still with the live scenery and animated sky at time zero, use
`?capture=day-preview&real&sky&skytint=day`, `?capture=golden-preview&real&sky&skytint=golden`
or `?capture=night-preview&real&sky&skytint=night`.
Plain `?capture=<name>` keeps the calibration view.
Run `node --test tests/*.test.mjs` from `kylemodel/` to check terrain, grass, shadows and sky transitions.

## Portfolio menu

The live view opens on a title over the sky (name and tagline). Clicking it shifts the camera so Kyle stands on the
left and a 3D menu (Portfolio, Experience, Education, Info: tilted glass panels that sway with the look-around) comes
in on the right; an entry opens that section in a glass panel. Esc, the panel's × and the top-left badge go back a
level; the URL hash follows, so a reload keeps the view. Portrait screens keep Kyle centred and stack the menu on his
hoodie; a section is a full-screen sheet there.

- **Your content:** `web/content.js` (the fill-in template, commented field by field) and your images in
  `web/content/` (`'content/<file>'` in content.js; the `placeholder-*.svg` files are stand-ins). Save and reload:
  no build. A mistake in content.js shows on the status line and the menu falls back to empty sections; the 3D scene
  is unaffected. A missing image shows a dashed box naming the path.
- **Code:** `web/portfolio_ui.js` (DOM + CSS 3D, not three.js meshes, so the lens and sky tint never touch it);
  `web/main.js` `SHIFT` holds the camera shift. The shift is a horizontal lens shift (`camera.setViewOffset`): the
  camera stays at the photo's camera, which `hair_strands.js` relies on, and the frame's bottom edge keeps its
  height. Off under `?capture` (stills stay bit for bit) and `?inspect`.

## Commands

| Command | What it does | Exit codes |
| --- | --- | --- |
| `npm run build [-- flags]` | `src/build_character.py` in Blender: builds every module, bakes, rigs, exports, optimizes, runs the contract tests on the staged files, then ships `kylemodel.glb` + `kylemodel.blend` | 0 shipped (or staged only, see flags); 1 nothing shipped; 2 shipped, but `--previews` failed |
| `npm run previews [-- flags]` | `src/render_previews.py` on `kylemodel.blend`: Cycles previews (see [Previews](#previews)) | 0 written; 1 failed (also when the web code or the .blend/GLB pairing cannot be read) |
| `npm test` | `test_kylemodel.py`: the GLB contract (stdlib only) | unittest's |
| `npm run check:bootstrap` | rebuilds from the inputs alone in a temporary copy (`KM_BOOTSTRAP_DIR=<new dir>` keeps it) and, when the shipped GLB records the same sources and inputs, requires the same bytes | unittest's |
| `npm run calibrate -- previews/<capture>.png [flags]` | `tools/calibrate.py`: browser capture vs photo, updates `calibration/` (see [Calibration](#calibration-loop)) | 0 written; 1 refused, nothing written; 2 usage (no capture) |
| `npm run optimize [-- in.glb out.glb]` | `tools/optimize.mjs` alone (the build runs it) | 0; 1 nothing written |
| `npm run placeholder` | regenerates `web/placeholder.glb` | |
| `npm run serve` | `web/serve.mjs`, the dev server (port 5180, root = the website folder) | |

Build flags (after `--`): `--no-bake` (reuse `textures/head_*.png`, allowed only when they are the ones the shipped
GLB recorded), `--uncalibrated` (ignore `calibration/`), `--skip hair,hoodie,…` and `--no-export` (stage in `build/`
only: the shipped files are never replaced by a partial build), `--previews` (render the previews after shipping),
`--allow-degraded` (ship even when a module fell back; see below). Blender without npm:
`$BLENDER -b --factory-startup --python-exit-code 1 --python src/build_character.py -- [flags]`.

Previews flags: `--look web|cycles`, `--only photo,turn,blink,breath`, `--samples 96`,
`--capture previews/<name>.png` (adds a browser capture to `photo_side_by_side.png`), `--allow-degraded`.

## Build pipeline

**Inputs** (a clean tree with only these builds; `npm run check:bootstrap` proves it):
`src/`, `tools/optimize.mjs` (+ `node_modules`), `package.json`, `reference/` (`kyle-reference.png` and `.webp`,
`landmarks.json`, `masks/{skin,hair,hoodie,tee,face,person}.png`), `calibration/` (`skin_correction.npz`,
`material_gains.json`), and `textures/env_sky_light_equirect.png` — **an input, not generated**: a snapshot of the
environment's sky light (`../sunset-environment/textures/sky_light_equirect.png`, copied 2026-11-27). The build warns
when the environment's copy has changed since. Every other file in `textures/` is generated.

**Steps** (`src/build_character.py`):
1. Preflight: every input above; the photo PNG against the WebP; the light constants (below); with `--no-bake` the
   reused head textures against the shipped GLB's record.
2. Modules, each building its objects into one scene: `head.py` (KM_Head + KM_Lashes, blink shape keys + arc
   correctives), then `eyes.py`, `hoodie.py`, `hair.py`, `hair_shell.py`. Materials of modules calibrated under the
   plain environment light (`CALIBRATED_UNDER = 'environment'`) are converted to the subject light **once**, together
   with their web calibration gain: base colour × `ENV_E_FRONT` × gain, written as `textures/X_subject.png`.
3. Bakes in the assembled scene: Cycles AO of the head, then `face_texture.bake` (`head_basecolor.png`,
   `head_orm.png`), vertex AO on the hoodie and tee, the eyes' occlusion map and catchlight (`eye_extras.py`). The Skin
   material starts from 8x8 placeholders in `build/placeholders/` in every baking build (the AO bake depends on the
   images it holds), so a warm build equals a clean one.
4. Rig (`KM_Rig`, from `common.skeleton()`), skinning from the modules' vertex groups, root extras.
5. Stage `build/kylemodel.blend`, export `build/kylemodel.staged.raw.glb`, `tools/optimize.mjs` →
   `build/kylemodel.glb`, contract tests on the staged pair, then `os.replace` into `kylemodel.glb`,
   `kylemodel.blend` and `build/kylemodel.raw.glb` (the raw export of the shipped GLB; the tests read its vertex data).

**Failures stop the build.** A failing module, bake, extra, missing input, placeholder texture, optimizer contract
change or contract test exits 1 and leaves `kylemodel.glb`, `kylemodel.blend` and `build/kylemodel.raw.glb`
untouched (the failed scene is kept as `build/kylemodel.failed.blend`). **Degraded steps fail it too:** a module that
falls back instead of doing its job (a name it reads from another module is gone, an optional step failed) calls
`common.degraded(step, msg)`; the build sets `common.STRICT`, so that raises `DegradedError`. A fallback whose error a
module swallowed is still listed in `common.DEGRADED`, which the build checks before the bakes and before staging.
`--allow-degraded` ships anyway (it overrides `KM_STRICT=1`); the list is in the log and in `extras.build.degraded`.
`KM_STRICT=1` makes any other run strict (a module's own test build).

**Reproducible:** the same sources, inputs, flags and calibration give the same GLB bytes, warm or clean
(`extras.build.sources` hashes `src/*.py`, `tools/optimize.mjs`, `package.json` and the optimizer's package versions).
The `.blend` is not byte-stable.

## The GLB

`kylemodel.glb`: 2.90 MB (gzip 2.47 MB), 11 meshes, 155,852 triangles, 15 textures (1.48 MB), a 12-bone rig
(`root` + 11 deform bones), blink morph targets on KM_Head and KM_Lashes.

| Mesh | Triangles | What |
| --- | --- | --- |
| KM_Head | 73,924 | face, scalp, ears (closed rounded shells), neck; `blink_L`, `blink_R`, `blink_L_mid`, `blink_R_mid` |
| KM_Eye_L / KM_Eye_R | 2,592 each | eyeball with iris and cornea, on bones `eye.L` / `eye.R` |
| KM_Lashes | 7,246 | dense lash cards (three upper rows, lower lashes, the closed-lid seam ribbon), same morph targets |
| KM_Hair / KM_HairCap / KM_HairShell | 2,350 / 2,942 / 17,405 | hair cards, the dark volume under them, the photo-projected hair shell (with the ear-top patches and the sheet behind Kyle's right ear) |
| KM_Hoodie / KM_Tee / KM_Cords / KM_Metal | 36,148 / 3,072 / 1,752 / 5,888 | fleece body, hood and sleeves; the tee in the hood opening; drawstrings; grommets and aglets |

`tools/optimize.mjs`: dedup, prune, weld; the arc correctives' (`blink_*_mid`) normal deltas zeroed (the normals of
a pose the face never takes: they flashed the stretched lid bright mid-blink); morph-target normal deltas shorter than
1e-3 (float noise, 86 % of the rest) zeroed; the web contract's alpha cut-offs written onto the materials; WebP textures (colour q90; normal maps
near-lossless: level 20 for the tiling fabric normals and the hair-card normal map, 80 for the others — lossy WebP's
chroma subsampling bends these normal maps by 3-18° on average); meshopt compression (`EXT_meshopt_compression`, required:
`GLTFLoader.setMeshoptDecoder(MeshoptDecoder)`). It writes nothing when the read-back contract (morph targets,
triangle counts, joints, extras, KM_ nodes, materials) changed.

**Root extras** (on the scene and on KM_Rig): `photo_origin_world`, `photo_camera`, `subject_gain`, `env_light_gain`,
`morphs` (every target with its weighting rule: `blink_*_mid` = 4w(1−w) of `blink_*`), `eye_mid`, `units`,
`web_contract`, `calibration` (sha256 of the files applied), `build` (flags, inputs, sources, steps, `strict`,
`degraded`, the head textures' sha256).

**Contract tests** (`test_kylemodel.py`, 27 + the opt-in bootstrap): names, skeleton, morph targets and their rules,
root extras, subject gain = 1/`ENV_E_FRONT` (mirrored in the test), the web contract and the Hair cut-off, no alpha
blending in the file, the Skin ORM and full-size textures, the eyes' occlusion map, catchlight texture (`*_cl`) and
clear coat (0.05-0.2), alpha textures, vertex AO, calibration hashes, no degraded steps, no morph-normal noise, no
normal deltas on the arc correctives, skin weights (head parts on head/neck only, eyes on their bones), budgets
(220,000 triangles, 6 MB, 16 textures), and, from the source alone, that every name a module in `src/` reads from
another one is defined there.

## Web contract (any consumer of the GLB)

The GLB is calibrated for one way of rendering it. `extras.web_contract` says so in the file:

```js
const gltf = await new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).loadAsync('kylemodel.glb');
await KyleCharacter.prepare(gltf, { renderer, makeIBL: env.makeIBL, environmentGain });   // required
const kyle = new KyleCharacter(gltf, { restGazeTarget: photoCameraWorldPosition, seed });
// place gltf.scene at extras.photo_origin_world (Blender x, y, z -> three x, z, -y; web/main.js setupPhoto)
// each frame: kyle.update(dt)
```

`KyleCharacter.prepare` (`web/character.js`):
* **Subject light:** every character material gets its own environment map, the environment's IBL × `subject_gain`
  (corrected by `env_light_gain` / `environmentGain` when the environment applies another light gain), then measures
  it: a white camera-facing surface must read 1 ± 4 % (`envInfo.subjectFront` in the viewer, 1.007 / 1.011 / 1.010
  today). Without prepare() the character is lit by the plain environment: 3.8-4.8x too dark (linear).
* **Alpha:** alpha-to-coverage on the MASK materials; the hair cards' cut-off 0.3 (already the GLB's `alphaCutoff`);
  the lashes drawn as blended coverage (transparent, no depth write: the only blended material), not cut out.
* Anisotropic filtering on colour and normal maps.
* **Fleece headroom:** 'Hoodie fleece' carries the photo's shading in its occlusion texture (`hoodie_occlusion.png`,
  second UV set) with its albedo and specular raised 3.5x (`km_fleece_headroom` in the material extras), so the map
  can brighten as well as darken. Correct because three.js's aoMap scales the image-based light and the character has
  no direct light: a punctual light, or `aoMapIntensity` below 1 on that material, makes the fleece up to 3.5x too
  bright. Interactions that add lights must account for it.

**Idle** (`new KyleCharacter(gltf, opts)`): breathing (13.5/min with jitter and occasional sighs; chest, shoulders
3.5 mm, a 1.2 mm bust lift that carries the head, neck counter-motion, arms hanging), a postural sway (the body leans
about the floor, ~2 mm rms at eye height, 0.1-0.3 Hz), glances (3-6 deg gaze shifts every 8-20 s that return, the
head taking 12 % of them, sometimes with a blink), blinks (gamma-distributed gaps, doubles, blinks with saccades and
gaze shifts, arc correctives), fixational saccades and drift, lids that follow the gaze down, a tiny head sway with
the eyes held steady. `?capture` freezes all of it (byte-identical captures). API: `blink()`, `setBreathing({rate, depth})`, `setLookTarget(vec3 | null)` (head and eyes share the turn),
`getState()`, `getEyeMid()`, `freeze()` / `unfreeze()`, `resetPose()`; parameters in `kyle.params`.

**Breeze** (`new Breeze(gltf, { strength })` from `web/breeze.js`, then `install()`, right after `new KyleCharacter`
while the bones are at rest; `update(dt)` each frame): a light, gusty wind as a vertex-shader displacement on the
hair's three layers (KM_HairShell, KM_Hair, KM_HairCap: they move as one) and on the drawstrings with their aglets
(KM_Cords, KM_Metal; the eyelets stay). Hair: the ends below the hairline swing (the hairline, the parting and the
top of the head stay still), up to 5 mm at full weight in a full gust; measured on screen at the photo framing (1448 px
tall, block matching over the visible hair): 1.0 px median / 3.2 px p90 in a median gust, 1.7 / 4.7 px (sides 6) in a
full one; a landscape window shows about 0.55x that. It moves in toward the head only as far as the hair lies outside
it, less at the ears, on the curtains framing the face and on the ends resting on the hood. Drawstrings: a pendulum per cord from its eyelet, ~2.7 mm
median and up to ~9 mm sideways at the aglet. Gusts come and go (strength p10 / 50 / 90 0.24 / 0.65 / 1). Nothing in the GLB changes;
`freeze()` / `unfreeze()`, `strength`, `getState()`; the look in `BREEZE`. The viewer exposes it as `window.__kyle.breeze`.

## Lighting convention: the subject light

The phone exposed Kyle about 4x brighter (and warmer) than the dim eastern sky behind the camera can physically
light him; the environment was calibrated to the photo's background, not to him. So the character is lit by its own
**subject light**: the environment's sky (same directions and colours) scaled per channel so that a surface facing
the camera receives irradiance 1. `common.ENV_E_FRONT` = (0.247, 0.207, 0.261) is E/π of the environment light (the
sky snapshot × `common.ENV_LIGHT_GAIN` = (1.20, 2.14, 1.30), the straw ground below the horizon) on a camera-facing
normal; `SUBJECT_GAIN` = 1/`ENV_E_FRONT` ≈ (4.05, 4.83, 3.83). The build recomputes E/π from the snapshot and fails
when it differs by more than 1 % (0.34 % today). Every character albedo is calibrated under this light, which makes
them physically plausible (linear red: skin ≈ 0.38, fleece ≈ 0.015, hair ≈ 0.01-0.015) and reproduces the photo: the skin
and hair-shell textures are the photo projected through the photo camera and divided by the subject light's
irradiance. The scenery keeps the environment's light.

## Calibration loop

`calibration/` holds rebuild **inputs** from the browser (the build fails without them unless `--uncalibrated`):
* `skin_correction.npz`: photo / capture ratio over the skin (linear), applied by `face_texture.bake` as one global
  per-channel gain plus a ±12 % local correction in the central face.
* `material_gains.json`: per-material base-colour gains (applied with the env → subject conversion). The fleece is
  measured on the hoodie body below photo row 1130, without the grommets, cords and aglets; Tee and Hair stay at 1
  unless `--with-tee` / `--with-hair` (`hair.py` fits its own tone ramp on captures at gain 1).

Loop: `?capture=<name>` → `npm run calibrate -- previews/<name>.png` → `npm run build`, once or twice (corrections
accumulate; the printed skin ratio is the accumulated correction's median, not this pass's change). The lips are
deliberately thinner than the photo's (and the eyes a little more open), so `calibrate.py` compares the capture with
the photo as the skin texture (`face_texture.feature_image`: the thinned lips, the opened lids)
reproduces it around the mouth (`face_texture.lip_thin_image`); comparing with the plain photo would paint a ghost of
the old lip border back on. For the same reason judge the mouth boxes against the thinned photo. The GLB records the sha256 of the files it applied (`extras.calibration`; a test compares them with
`calibration/`), and `calibrate.py` refuses (exit 1, nothing written) a capture of a GLB built with other files, an
`--uncalibrated` GLB without `--reset`, or `--reset` on a calibrated GLB; `--force` overrides. To start over: build
with `--uncalibrated`, capture, calibrate with `--reset`.

## How it was made

1. **Photo analysis** (`reference/`): 318 landmark points traced on 2-8x gridded crops (lids, irises, nose, lips,
   chin, face, hair and hood outlines, ears, neck, brows; `landmarks.json`, overlay `tools/draw_landmarks.mjs`), and
   masks (`tools/make_masks.py`). The camera is the one the environment solved for the photo (65 mm, f = 2614 px,
   1.62 m high, pitched 0.8°). With a 62 mm pupil distance the eyes are 1.31 m from the lens, 1.66 m above the
   ground (about 1.77 m tall).
2. **Head** (`src/head_shape.py`, `src/head.py`): an analytic head (skull vault, a face block
   built from the photo's widths and heights with anthropometric depths, lid spheres around the eyeballs, the neck),
   meshed as a constrained Delaunay triangulation (1 mm at eyes and lips); eye openings and the lip line cut from the
   photo; the posed head warped so the landmarks and the face silhouette project onto the photo (< 0.2 px), and the
   neck beside the jaw fitted to the photo's skin outline; the jaw's underside meets the neck in a wider smooth blend
   (`k_jaw`, `jaw_border_k`, `k_jaw_neck`: the crease under the jaw is much milder from the side and below, max
   dihedral 33 -> 21 deg; a soft inflection remains at the jaw-neck corner from +-60 deg below); blink shape keys
   with arc correctives. The upper lid moves rigidly up to just below the photo's crease row (traced per column), with
   extra lid vertices for the 5-10x stretch, so the open lid keeps the photo's crease and the closed lid shows none;
   the closed seam meets at the corners; the eye outlines lie on the traced lids (`LID_ON_SURFACE_MM`).
   **Ears** (`head_shape.ear_shell`): each a closed, rounded shell: a plate with thickness carrying the helix (a
   rolled rim), scapha, antihelix, concha, tragus, antitragus and lobe, a back that mirrors the front's relief, the
   face-side margin drawn into the head; two UV islands unrolled by arc length; fitted to the photo's visible lower
   ears (contour 5.0 / 4.7 px, flare priors). The photo framing shows the photo's ear; the parts it never saw take
   the cheek's skin. **Lips**, a little thinner than the photo's at the user's request (2026-11-28):
   `head_shape.MouthThinning` derives one thinned vermilion outline (about 12 % less height at the midline, 0 at the
   corners; `LIP_THIN`) used as the fit's vermilion targets, the mesh's border ridges and a warp of the photo texture
   around the mouth (`face_texture.lip_thin_uv`), and the lips' forward volume is reduced (`LIP_BULGE_KEEP`). The
   traced landmarks stay the photo's measurement. **Eyes**: the photo's opening. Round 5 opened them a little at the
   user's request (2026-11-29, with a second photo, `reference/user-photos/`); in round 6 the user sent a crop of the
   reference photo's own eyes ("make the eyes be like the screenshot") and they are the photo's again: `EYE_OPEN` is 0
   for both eyes, which makes `head_shape.EyeOpening` (MouthThinning with negative thinning: it opens each eye about
   its canthal line, the upper lid by `EYE_OPEN[eye][0]` of its height at the middle, 0 at the canthi, the skin band
   above it compressing over `EYE_OPEN_BAND_PX`) the identity. The machinery stays: the head reads `opened_eyes()`
   (fissure chains, lid bands, crease rows) and the skin bake reads the photo through `face_texture.feature_uv` (lips
   and eyes). With the round-6 lashes the visible opening matches the photo's (`build/verify/r6/tools/aperture.py`:
   pixels brighter than L 55 inside the eyes R 495 / L 483 vs the photo's 523 / 461, round 5 442 / 424; mean open rows
   R 6.9 / L 7.0 vs 6.8 / 6.6, round 5 9.5 / 9.6, a column-relative measure that darker lashes inflate a little).
3. **Skin texture** (`src/face_texture.py`): the photo projected onto the mesh (z-buffered,
   skin pixels only), the sky's sheen as three.js computes it taken out, delit with the subject light, the skin
   calibration applied; unseen skin (forehead under the fringe, sides, neck) filled; AO from the assembled scene
   (hood, hair, ears) in the ORM's red channel, roughness in green. The lid skin the blink stretches is mapped by its
   closed shape and coloured from the lid above the crease; near the projection's side edge the photo's darkness goes
   into the occlusion map (no two-tone cheek in profile); obliquely seen nose texels have their redness capped; along
   the hair edge the head carries the photo itself (skin and wisps). The fill carries the photo's own cheek skin
   detail (`skin_detail`) and continues the photo's shading smoothly over the whole head (`CONT_ALL`): no blocks,
   seams or banding on the cheeks and jaw from the side; the jaw crease is rougher (`ROUGH_JAW`: the sky's horizon
   reflected there as a light line along the jaw); the photo is read through the lip thinning.
4. **Eyes** (`src/eyes.py`, `src/eye_extras.py`): iris from the photo, a clear coat (~0.10) for
   the tear film, a painted catchlight disc (the dim sky behind the camera cannot make one), an occlusion map from the
   lid outline (no ring of sky reflection around the opening) and a per-eye shade vertex colour (`EyeShade`: each
   eye's own lid shadow and a sclera gain); the sclera is warmed per channel (`SCLERA_GAIN`). **Lashes** (`head.py`
   lash section, rebuilt 2026-11-28 after the user's "you forgot the eyelashes" and "a little thicker"): one card per
   lash group plus a crossed card for profile views, in three staggered upper rows. Since round 6 ("thicker a bit ...
   not separate ... eyelash hair is closer") a card holds one or (80 %) two groups of 4-6 strands 0.12-0.16 mm wide
   whose roots spread 0.40-0.55 mm, so the strands fill the card's width, and they stay almost parallel (they gather to
   80 % of their spread, `LASH_CLUMP_TIGHT`): a dense fringe, not separate spiky clumps; less jitter between cards, no
   thinned stretches (`LASH_UP_PITCH_EYE`, `LASH_UP_KEEP` 1), the loose back row a little denser. They leave the lid
   forward-down, are longest (~8 mm) in the outer two thirds, ~12 % shorter and 3-4 deg less steep than round 5's so
   the fringe hugs the lid instead of covering the iris's top (round 6's first try, a third more cards and wider
   strands, read as heavy eyeliner: 2-5x the photo's darkness); lashes stop short of the catchlights (`LASH_CATCH_PX`
   3, the card's half width included). Short, sparse lower lashes on the lower lid margin; a seam ribbon opens along
   the closing lid so the closed eye reads closed (a dark lash line); upper lashes turn with the lid (`LASH_TURN`). One
   1024x512 atlas with 16 slots (`lash_basecolor.png`, clamped), drawn as coverage in the viewer. KM_Lashes is no
   hair-shell obstacle. (At the inner end, more extra cards, `LASH_UP_EXTRA` 0.8 mm apart from their own stream, and
   fewer loose-strand cards, `LASH_LOOSE` 0.2: up close they showed as separate, blunt strands there.)
5. **Hair** (`src/hair.py`, `src/hair_shell.py`): two layers. The **shell** (KM_HairShell, 17,405 triangles) is a
   radial surface around the head, fitted to the photo's hair outline, carrying the photo's own hair projected through
   the photo camera with its soft matte as alpha (MASK, alpha-to-coverage in the viewer, opaque along the skin down to
   matte 0.15 so the photo's own soft hairline shows); the fringe is shell only. Where the photo's hair is mixed with
   the background (the outer band of the side curtains) the shell paints dense side hair instead; patches drape it over
   the ear tops and take over the cap faces the camera sees; its hem ends in soft pointed locks; where the photo camera
   never saw it, lock-scale strand colour. Around the ears (`EAR_HEM`, 45-65 mm from the pinna) the hem's alpha comes
   from tapered locks (`hem_locks`) instead of the photo's matte dragged across grazing texels: a soft edge lying on
   the head from the sides and the back, its lock ends at different heights (0-9 mm up since round 6, opaque from
   22 mm; round 5's 0-4 / 12 mm read as a straight cut). The ear-top patch: texels the photo camera sees
   through the shell's transparent front layer follow the photo (`EAR_SEE_THROUGH`), texels the face hides carry no
   hair (`EAR_PATCH_FACE_HIDDEN`), small opaque alpha islands near the ears are cleared (`EAR_ISLANDS`), and its unseen
   hair is lightened (`EAR_PATCH_UNSEEN_GAIN` 1.7, against a near-black block on the ear tops from the side; probably
   part of the lighter, warmer hair behind the left ear seen from +60 to +155 deg). At the outer eye corners the shell's edge band is
   lowered onto the temple (`corner_radius`, 2.5 mm clear) and dark lash pixels by the canthi are no hair
   (`corner_islands`): from the side the hair frames the eye without lying across its corner. The **cards**: 1,536 cards are built along guides over a scalp cap, then
   those that lie under the shell or that the photo camera sees are removed; KM_Hair ships 1,175 quads (2,350
   triangles) for the side and back breakup. Shell, cards and cap share one smooth neck-share weight field (no sliding);
   the shell keeps 3.4 mm from the hood at rest (>= 2.1 mm in every idle and look pose). Hair rides on the head and
   neck bones only. Behind and below Kyle's right ear (`RIGHT_NAPE`, round 5: "fix the hair on the left side") the
   photo camera sees the shell's inner side lying in the hood's folds: there its normals are smoothed over the mesh and
   the inner side's face the photo camera (it lies in the shade of the neck and the hood, which the image-based light
   does not know: facing up into the sky it was lit 2-8x the curtain above; exported as custom normals, the bake lit
   with the same ones), KM_HairCap's faces are dropped instead of moved into the shell, and the inner side's texels the
   camera sees face-on take the photo's own hair colour; the rest of the hair renders as before (photo framing captures
   differ by < 1 level outside the zone). **Behind Kyle's right ear** (`EAR_BACK`, round 6: "fix the straight hair edge at
   the top of the ear"): the curtain's front layer ended in a ruler-straight cut at the ear's top (photo row ~755) with a
   bluish line under it, and below it the photo camera looked through a gap at the inside of the back hair ~13 cm
   further back. The radial shell cannot hold the forward-facing front of the hair hanging behind the ear (a near-
   vertical wall between the ear's rim and the curtain flared ~25 mm out behind it; extending the shell's existence
   there hung a flap over the ear from the side). A patch does: a sheet facing the photo camera 3 mm behind the ear's
   rearmost point (one plane), over the photo's hair from the outline to the ear's rim and, below the lobe, over to the
   jaw and neck, from under the cut down to the hood; it bakes like the ear-top patch (the photo's colour and matte where
   the photo camera sees it, its own UV island; not the ear-top patch's unseen-hair lightening) and rides on the head
   and neck (the `geo.js` suite's 77 idle and look poses: no crossings, the shell's least hood gap still 2.14 mm). Its
   top takes the curtain band's
   colour as it renders just above the cut (`EAR_BACK_BAND`, scaled by the light there, `EAR_BACK_REF`: 0.34 of the
   sheet's), fading to its own by row 780; the back faces of the ledge the front layer curls into over the ear top,
   in front of the sheet, are cleared (`EAR_LEDGE_*`: the bluish line). After an independent image review: under the
   front layer the sheet stays 2 px inside the main shell's outline (`EAR_BACK_TOP_ROW`, `EAR_BACK_INSET_PX`: it
   stuck out as a dark hook at the ear's top) and its outline steps diagonally (triangles, not 3-px stair steps).
   Tried and dropped (each made the hem over the ear worse from 60-130 deg, because the texels the photo camera sees
   from behind at the cut are the hem's outside from the side): darkening the cut's over-lit texels, clearing the
   ledge out to the outline, and lock ends cut into the cut. At the photo framing the hair now runs on past
   the ear: the tone step under the old cut spreads over ~28 rows instead of 6 (`build/verify/r6/tools/hemline.py`, the
   photo's ~18) at half the strength; from the side the sheet lies edge-on behind the ear.
6. **Hoodie** (`src/hoodie.py`): body field meshed and warped to the photo's outline, hood and body with the photo's
   own large-scale shading as an occlusion texture (`hoodie_occlusion.png`, with the fleece headroom above), a tiling
   fleece normal map (512²), vertex AO baked in the assembled scene (`common.VERTEX_AO`), braided cords, grommets and
   aglets traced from the photo, the black tee in the hood opening.
7. **Assembly** (`src/build_character.py`): above; `src/common.py` holds the frames, camera, names, light constants
   and the spec every module shares.

### Web rendering details (three.js has image-based light only: no shadows, no occlusion)

* **Occlusion maps:** the skin's (head AO, in `head_orm.png` R) and the eyes' are glTF occlusion maps, which three.js
  applies to the IBL's diffuse and specular light; the hood's shading is an occlusion texture; the hoodie and tee
  carry their AO as vertex colours (their fabric textures tile).
* **Blink arc:** a morph moves each vertex in a straight line, so halfway through a blink the lid would cut through
  the cornea; `blink_*_mid` put it back on its arc, weighted 4w(1−w) from the blink weight w (`extras.morphs`).
* **Lashes:** strands of ~0.1 mm shrink below a pixel at the photo framing, where an alpha test loses them; the
  viewer draws them as coverage (fractional alpha, blended) and keeps a crisp cut-out up close. The lens path blends
  in linear light; the canvas path (?nolens, ?noenv, the early frame) blends sRGB-encoded values, so
  `coverageGLSL` converts the coverage there (a' = 1 − (1 − a)^(1/2.2)) and both paths show the same lash line
  (before this, no-lens judgements overstated the lashes about 2x). On a 1x desktop display the eye is ~31 px wide
  and the lashes read as a darker lash line, as the photo does at that scale; on phones and zoomed in they read as
  lashes.
* **Lens on Kyle:** the environment's lens (softness 0.8, a 4.5 % veiling glare, chromatic aberration, vignette,
  grain) is a portrait lens here: within a view-depth band around Kyle it keeps softness 0.25 and none of the veil
  (`web/main.js` SUBJECT_SOFTEN, SUBJECT_VEIL; `environment.js` header, changes 1 and 4), because his textures are the
  photo and already carry its camera's softness and glare (the full lens halved the eyes' fine detail and lifted the
  lash line ~14 levels). Aberration, vignette and grain apply to him as to the scenery.

## Web port 2026-12-04 (strand hair + sky shadows)

**Face identity rule.** Kyle's face must look exactly like the current website face.
- The front hair at the photo framing stays today's photo hair (the GLB's shell, cards and cap).
- `?capture` output is byte-identical to the site before the port unless `?strandhair` / `?shadows` are given. Without
  them, neither module is even loaded.
- Checks: `build/verify/port/polish/checks.sh` (capture + `pt-base-*` byte identity) and `restid.sh` (face boxes at the
  rest photo).

**Switches** (live view; `?capture` defaults to today's hair and no shadows):

| Switch | Effect |
|---|---|
| `?nostrandhair` | Today's hair exactly (strand_hair.js not loaded, no hybrid cut). |
| `?strandhair` | Turns the strand hair on under `?capture`. |
| `?strandphone` | Forces the 12,288-strand phone prefix. |
| `?strandfull` | Forces all 32,768 strands. Default: the prefix (built and drawn) on coarse-pointer or small screens, weak GPUs and software renderers. |
| `?noshadows` | No sky shadows (kyle_shadows.js not loaded). |
| `?shadows=high\|low\|off` | Fixes the tier. Default: high on desktops; low on phones (5 directions x 384 px); off on software renderers (SwiftShader, llvmpipe). `off` does not load the module. |
| `?noshadowauto` | Turns off the slow-device steps. By default, after the reveal, when >= 75 % of frames take more than 20 ms over 2 s of frames, it steps the shadows high -> low -> off (straight to off when frames average over 60 ms), then the strands to the phone prefix. A single frame over 100 ms is a hitch; three in a row count. An explicit `?shadows=` tier keeps the shadow steps out. |

**Design.**
- **Hybrid hair** (`web/hair_strands.js` HYBRID, `web/strand_hair.js`).
  - The GLB's photo hair is kept in front.
  - The strands (`web/strands/`, regrown on the unrefined head: `tools/webhair/README.md`) replace it at the sides and
    back through one cut weight W: head azimuth past the front band, a top plane and the ears.
  - Beyond the live view's angles a view takeover lets the strands take the front too (a side or orbit camera).
  - The shell's ragged edge, the seam at the ears and the strands' lift onto the shell's envelope are shared GLSL. The
    shadow depth pass uses the same code and uniforms (`patchDepth`).
  - The seam (fix pass): per side and stateless. The ear zone of the side turned toward the camera dissolves into the
    strands by smoothstep(8, 14 deg) of the view's yaw in the head's frame. The other side, and both sides at rest and
    in the look-around, stay the photo's hair. (It replaced a hysteresis switch at 3 deg that flipped both ears during
    the idle sway.)
  - The strands download once `kylemodel.glb` is in. The loading screen waits up to 1.5 s for their install once their
    data is in, so the swap is not seen.
- **Sky shadows** (`web/kyle_shadows.js`). Occlusion of Kyle's indirect light from depth atlases (8 + 3 sky/ground
  directions, high tier).
  - **Rest-normalised:** the shading is multiplied by visibility(pose) / visibility(rest pose). At rest the ratio is
    exactly 1, so the face as built is untouched.
  - **Unseen surfaces:** surfaces the photo camera never saw get absolute occlusion, fading in with the view angle
    from the photo (12..40 deg; for Skin 28..40 deg, past the live range).
  - The face mask (above the jaw line, in front of the ears) is never shaded.
  - **Skin** (`SHADOWS.skin`): the neck, jaw, ears and scalp may only darken in the live views (`min(1, ratio)`,
    `skin.rel` 1). A ratio above 1 had lifted the photo's baked jaw shadow on the throat (a pale band, the creases
    brought out); darkening only, the neck shades under the jaw as the head turns or dips.
    - Shadows show on the hair, the strands, the clothes and the neck.
    - `skin.rel` 0 keeps Skin exactly as built in the live views.
- **Stills** (harnesses): `__kyle.settle(camera)` makes the hair and the shadow atlases a function of pose and view
  only. `__kyle.shadowGovernor` exposes the tier-safety state; its `fake` field (ms per frame) is for tests.

## Phone mode 2026-12-05 (iPhone)

The same site, made to run smoothly on a phone (`web/phone.js`, hooks marked `---- phone` in `web/main.js`). On a phone
the scene is a still photograph that breathes:
- **Still scenery.** No wind in the trees or ground cover (the environment's wind clips are not advanced) and no
  look-around (the camera stays at the photo's camera; dragging does not move it).
- **Gentle motion.** The sky drifts at half speed; Kyle keeps his idle (breathing, blinks, eye movements) with a lighter
  breeze in the hair (0.6x).
- **30 fps cap.** Everything that still moves is slow, so frames are capped at 30 fps: half the GPU work of 60 Hz, a
  cooler phone. The slow-device governor reads "slow" as missing the cap (about 41 ms), and on a phone its last step is
  a lower pixel ratio (1.6, then 1.35).
- **Cheaper post.** The portrait defocus (DoF) is off: at phone sizes it blurs at most about 1 device px. The sky draws
  after the scenery and Kyle, so its procedural clouds and stars are shaded only where the sky shows (same picture). The
  canvas keeps its MSAA, so Kyle is antialiased the same before the environment arrives or if it fails.
- **Light scenery file.** `sunset-environment/sunset-environment.phone.glb` (built by `sunset-environment/tools/phone.mjs`,
  `npm run phone` there): textures at half size except the sky, far trees' foliage cards thinned to 45 % (the kept cards
  scaled up), far houses and far bark simplified (error-bounded at 8 / 5 cm, borders locked: no window, door or trim is
  lost; the build fails if a primitive loses over 2 % of its area). 25.4 MB instead of 37 MB, about 2.5x less texture
  memory. `npm run optimize` rebuilds it after the full file, and it records the full file's sha256
  (`asset.extras.phone_build`). Kyle's light
  comes from the sky only, so his face is unchanged (face box diff 0.03 levels mean). If the file is missing, the full
  one loads. **Deploy it next to `sunset-environment.glb`.**
- **Covered screen.** While a section's sheet covers the screen (portrait), nothing is drawn: the canvas keeps its last
  frame behind the glass.
- **Lost graphics context.** iOS drops the WebGL context of a page left in the background. After the reveal the page
  then stops drawing and reloads when it is shown again (the URL hash restores the open section). The immediate reload
  happens at most once a minute (sessionStorage): a second loss soon after keeps the last frame, the menu and sections
  still working, until the user leaves and comes back to the tab, instead of a loop.
  This applies on desktop too (before, a desktop that lost its context after the reveal kept a frozen frame for good).
- **Interface.** Edge to edge (`viewport-fit=cover`) with safe-area insets, "Tap to explore", 44 px close button and
  larger tabs and links on touch screens, a compact menu on landscape phones (touch screens only: a short desktop window
  keeps the desktop layout). The UI font is Avenir Next first
  everywhere, so iPhones show the same face as the Mac (Safari had picked SF Rounded through `ui-rounded`).

| Switch | Effect |
|---|---|
| `?phone` | Phone mode on (try it on a desktop). Default: on for a coarse pointer with a screen under 600 px on its short side; never under `?capture` or `?inspect`. |
| `?nophone` | Phone mode off (the desktop behaviour on a phone). |
| `?phonefps=<n>` | Another frame cap (10-120). |

Desktop, tablets and `?capture` are unchanged byte for byte (`?capture` md5 `ddb569c2...`; desk and photo stills
identical to HEAD).

## Previews

The likeness reference is the **browser capture** (`?capture=<name>`), not a Cycles render.
`npm run previews` renders the shipped `kylemodel.blend` in Cycles with a **web look** (camera rays only, the glTF
occlusion maps, no SSS, the web contract's cut-offs and coverage) into `previews/`: `_photo_render.png`,
`photo_match.png`, `photo_side_by_side.png`, `turn_*.png`, `blink_*.png` (w = 0, 0.35, 0.5, 1 with the correctives),
`breath_{rest,in}_{front,q_R}.png` (`web/character.js`'s breathing, read from the file). `--look cycles` renders the
physical look (real occlusion and SSS: too dark under the hair, not the site; the fleece headroom undone) into
`previews/cycles/`. Every image is
captioned with the build (`build <first 12 of the GLB's sha256> (<date>)`), and `previews.json` records the GLB and
.blend sha256, `extras.build`, the look, samples and render times. The run fails when the `.blend` is not the shipped
GLB's build or when `web/character.js` no longer has what the web look mirrors (`--allow-degraded` renders anyway and
records it). Timing on this Mac (Metal): 14 renders at 96 samples in 31-43 s (web look) or 35-46 s (cycles look). Re-run
after every shipped build (or `npm run build -- --previews`).

## Files

| Path | What |
| --- | --- |
| `kylemodel.glb` | the character for the web (skinned, blink morph targets, extras: placement, light, web contract, build record) |
| `kylemodel.blend` | the assembled scene of the same build (textures packed) |
| `reference/` | the photo (`.png` read by the build, `.webp` original), `landmarks.json`, `masks/`, `overlay.png` |
| `calibration/` | browser calibration inputs (`tools/calibrate.py`): keep them with the sources |
| `src/` | build modules; `common.py`: frames, camera, names, light constants, the strict/degraded switch |
| `textures/` | generated textures, except the input `env_sky_light_equirect.png` |
| `web/` | viewer (`main.js`, `index.html`), environment loader (`environment.js`), character controller (`character.js`), breeze (`breeze.js`), dev server (`serve.mjs`), fallback mannequin (`placeholder.glb`) |
| `tools/` | `optimize.mjs`, `calibrate.py`, `make_placeholder.py`, landmarks overlay, masks, contact sheets |
| `build/verify/` | review rounds (findings, fix reports, crops) and `tools/`: the measurement tools (regions, crops, poses, hair, hood, eyes, live view; `tools/README.md`) |
| `previews/` | Cycles previews (+ `previews.json`, `cycles/`) and browser captures |
| `build/` | throwaway: staging (`kylemodel.glb`, `.blend`, `kylemodel.staged.raw.glb`), `kylemodel.raw.glb` (the shipped GLB's raw export, read by the tests), `placeholders/`, `kylemodel.failed.blend` |
| `test_kylemodel.py` | the GLB contract tests |
| `package.json` | npm scripts and the optimizer's dependencies |

## Known limits

* One frontal photo: the profile and the back of the head are inferred from anthropometry, not measured; a side
  photo would let the nose, lips, chin and the skull's back be fitted too.
* Off the photo's view the hair is cards over an inferred shell, and the ears are generic rounded shells fitted to
  the visible lower ears (thin seen edge-on at +-90 deg; the right ear's back rim reads as a light strip from -90).
* Around the ears, off-axis only (0.3-1 m, 60 deg or more to the side; none of it at the photo framing or on the live
  page, final check of 2026-11-28): the hem over the ears still reads fairly even from straight side views (its lock
  ends now end 0-9 mm apart, round 6, but the texels the photo camera half sees keep the photo's opaque alpha); a
  hard-edged dark block wraps the front-top of the right ear at -90 (smaller on the left at
  +90); a grey edge-on lock tip (a "fin") at the hem's back corner over the right ear at -130; behind the left ear
  the hair is warmer / lighter (a reddish-brown smudge from +60 to +155 deg) with a few low-contrast sawtooth marks
  from the hem's lock tips; a few skin pinholes behind the left sideburn; from below, a dark cap facet at the left
  temple. At the outer eye corners the lowered hair edge carries the photo's soft hair-to-skin ramp (a flat lighter
  strip from +45 to +90). The new lashes read as a dense dark brush from profile and from above.
* The ear R region is ~4 levels darker than the photo at the photo framing (the model's lobe ends 1-2 px higher);
  the eyes box sits at (-3, +1, 0); the model's upper lash line is darker than the photo's (`eyes/lashprof.py`: min L
  0.23-0.73x linear, darkest at the outer thirds; band height 0.8-1.2x): the user's choice (thicker, dense lashes),
  not an error to calibrate away.
* Behind and below Kyle's right ear (the photo framing's left; round 5, `hair_shell.RIGHT_NAPE`) the photo camera sees
  the shell's inner side, which follows the hood's folds: there its normals are smoothed and, on the inner side, face
  the photo camera (shading only), the cap's faces are dropped (they showed as thin diagonal shards) and the texels the
  camera sees face-on take the photo's own hair colour. No more grey, plastic streaks; on hair pixels behind the lower
  ear the capture reads [23 17 20] vs the photo's [26 21 17] (before [28 21 24]). Off-axis (-130 deg) the lower back
  hair on that side is smoother and flatter than before (no holes, same brightness). Since round 6 the sheet behind
  the ear (`EAR_BACK`) covers that zone at the photo framing; still there: the band of the curtain just above the old
  cut is darker than the photo (L ~11 vs ~25: the synthesized dense side hair) and the hair below it is darker and
  more opaque than the photo's thinning curtain (L ~22-27 vs ~32-45, the photo's trees show through it); a light
  fleck of a few px at the outline at the old cut's outer end (the ledge's end, seen from behind and lit from the sky;
  the original build had a similar one beside it; removing it cost the hem from the side, see 5. Hair); up close
  from the front (0.3 m) the hair above the ear still ends in a fairly straight hem over the new curtain (as before
  this round); from below (-25 to -45 deg, 0.22 m) the sheet shows as a flat curtain with vertical strands behind the
  ear. Up close the inner ends of the upper lids still show a few blunt lash groups.
* three.js has no subsurface scattering and no shadows from the IBL: the photo's own shading lives in the textures,
  so the character is right from the front and flatter from the side.
* Not modelled: the lock of hair that hangs in front of Kyle's left jaw in the photo (a geometric lock read as a flat
  dark patch on the cheek from 30-90 deg; painting it on the skin streaks from the side), the crown's flyaway
  strands, and a thin strip of hair over the edge of Kyle's right cheek (~120 px at the photo framing).
* Off-axis: the side and back hair reads somewhat like a helmet (inferred shape, synthesized strands); a few
  see-through specks remain at the lower back outline; the shoulder tops show the photo's baked highlights; the nose
  tip stays slightly red at -90 deg. The closed lids read as a flat, slightly pale oval with a thin grey crease ring
  (the dark closed lash line is new).
* Head turns beyond the idle (look targets at the +-12 deg clamp, which the viewer does not set yet): the hair cap
  shows past the shell's edge on Kyle's right, and a slit opens beside his left jaw.
* The photo-right band between the neck and the hood is the hood's lining, as in the photo (not the tee).
