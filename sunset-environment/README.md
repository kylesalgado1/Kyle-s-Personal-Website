# Lavender sunset environment (v4, photoreal)

A 3D recreation of the background of the reference photo: the pink-lavender
afterglow sky, dark-brown dry East Bay hills with scrub in every gully and oak
woodland on their lower slopes, a neighbourhood of stucco/tile and
sided houses that climbs the foothills, half-hidden by yard trees, an asphalt road with a street light and
a painted stop bar, a patchy dry grass field, and the raised, straw-covered lot
where the viewer stands. The person in the photo is not part of the scene.

The layout is a believable reconstruction, not a survey of the real place. It
was tuned against the photo with `tools/compare.py` through the photo-matched
camera, measuring each material in its own box in the photo and in the render
(the v2 boxes partly sampled sky and the person's hoodie):

* Skyline: within 4 px (0.1°) of the photo at every column either side of the person; summit 6.2° above the horizon, a saddle on its left, the right shoulder falling to 3.6°. v4's terrain changes are built so they cannot move it (see "What changed in v4").
* The subdivision climbs the foothills to about 3.8° above the horizon on the left and centre and 3.3° on the right, as in the photo (v3: 3.0°), so only the upper hill face is open grass.
* Colour, sRGB levels (render minus photo, photo-match camera, lens effects off; measured on v4, before the field and first-row rebuild below, which brought the dry field to -5 to -2; `tools/compare.py`'s yard-trees box now falls on the rebuilt tile house):

| Material | v4 | v3 |
| --- | --- | --- |
| Sky (top, horizon band) | within 4 | within 4 |
| Hill face, left / right | -8 to -6 / +3 to +7 | -2 to +3 / 0 to +3 |
| Yard trees | 0 to +1 | -6 to -1 |
| Stucco wall | +4, -2, -9 | +4, -2, -8 |
| Dry field | -11 to -5 | -12 to -6 |
| Road | -7 to -2 | -6 to -1 |
| Lot (straw) | -2 to +6 | -2 to +6 |

* Texture contrast (value std, photo / v4 / v3): hill faces 8.4 / 8.8 / 4.9 (left) and 7.3 / 11.8 / 5.8 (right); lot 16.6 / 11.2 / 7.9 and 16.1 / 16.7 / 11.2; yard trees 15.2 / 16.8 / 18.8. The hill's 5-95 % luminance spread is 33-37 levels (photo 38, v3 17).
* Known differences: the hill's mean is 6-8 levels darker on the left face and 3-7 brighter on the right shoulder than the photo (the relief light comes from the upper left), and the right shoulder is now more contrasty than the photo (std 11.8 vs 7.3); tree crowns are slightly flatter than the photo's at the 2-8 px scale and a few shaded left rims still show soft oblique 'frond' strokes; the field is about 5 levels short of red (dry-field box -5 / -2 / -2; v4 -12) and its cover is already at the 8-bit tint cap; the near field's fine texture is smoother than the photo's (high-pass std 3.4-4.7 vs 4.7-5.8), the pale left strip lacks the photo's light tips and dark stems, the bank's crest is about 3 levels brighter and the lower bank about 5 darker than the photo's; the back fence over the right bank still reads as one grey band; the tile house sits about 90-125 px left of the photo's in the photo-match view (chimney ~90 px, the projection's double window ~120 px) and shows one chimney (the photo two); the photo's road widens into an intersection on the left; the photo is softly defocused beyond the road (portrait mode); the scene only has the lens softness of a non-portrait shot.

## What changed in v4

* **Houses climb the hill.** `terrain.FOOT_A` lifts the foothills by `FOOT_A × (1 − up)^1.5` of the ridge height, which is exactly zero at the crest, so the fitted skyline does not move (checked: 0.0000° change at every column). Nine hillside contour streets (`placement.HILL_STREETS`, 1.15-2.07 km) carry ~1,160 more houses up to `hood_limit_height` (about 4° above the horizon on the left, lower on the right shoulder). Lots whose ground falls more than 2.8 m across the footprint are skipped (the foundation skirt is 3 m). Hillside streets only run where houses stand, without sidewalks.
* **Cheap distant LODs.** Houses beyond 1.25 km use a new `xfar` LOD (`houses.py`: uncut walls with flat window/garage quads, roof slopes only; ~130 triangles vs ~280), trees beyond 1.25 km an `xfar` LOD (the far construction on a 64-triangle budget). The web export also deletes house faces that point away from the fixed camera position (~107k triangles). With three times as many houses, the house meshes are smaller than v3's (216k vs 253k triangles).
* **Hill relief.** The painted hill texture now carries the light and shade of the terrain (`layout.relief_grid`): sky-view factor from horizon scanning, the slope toward the bright afterglow (upper left and behind the ridge, `RELIEF_L`), and ridge/hollow curvature. Lit faces get warmer straw and shaded ones cooler brown (`RELIEF_WARM`). Ravines on the open upper face are carved deeper (`terrain.FOLD_GAIN`, only hollows, so nothing rises). The gully scrub strokes are fewer and follow only the main drainage lines, the blurred coyote-brush blotches are gone, hill oaks are crisp single crowns, and yard colour is painted only where houses actually stand (steep unbuilt slopes stay grass).
* **Valley haze.** The haze thins with height (`post.HAZE_HSCALE` = 130 m): `haze(d, z) = HAZE_MAX × (1 − exp(−(d − 120) / 600)) × (1 − e^−u) / u`, `u = z / 130 m`. The valley floor keeps v3's haze; the hill faces 150-250 m up get about half, which is what lets them keep the photo's dark ravines (the photo's darkest hill pixels are darker than v3's 10 % haze floor alone). `layout.HILL_TINT` restores the lavender-brown of the open grass that the thinner haze no longer adds.
* **Sharper sunset.** `src/sky_detail.py` adds a camera-only high-resolution sky patch (`Sky detail inset`, 4096×1392 texels over ±48° azimuth, −1.5° to 31° elevation: ~43 px/deg, twice the dome's density). Inside the photo's frame it restores the photo's own fine cloud structure; elsewhere each 32 px patch takes the high-pass of the best-matching photo patch. The detail fades out at the inset's border, so it meets the dome without a seam. Fine-detail energy in the hero sky: +75 % (Cycles), the browser keeps ~93 % of it after WebP.
* **Camera.** A phone-camera lens after the haze, identical in Blender (`post.add_lens`, compositor) and the browser (`makeLens` in `web/main.js`): optical softness (`LENS_SOFTEN` 0.8: a 3×3 binomial blur mixed in at 80 %; a raw Cycles frame is about 2.5× crisper at the pixel scale than a phone photo, everywhere; the strength was picked by three independent judges from renders at 0-2, one of them measuring edge widths on the photo's in-focus subject), lateral chromatic aberration (0.07 %), veiling glare (a 4.5 % mix with a Gaussian blur of radius 3 % of the width: the sky bleeds softly over dark silhouettes), a circular vignette (−18 % linear at the corners) and photon-like grain (~1.5 sRGB levels, animated in the browser, added after the softness so it stays crisp). `render_previews.py --lens off` renders without it, for calibration.
* **Tree crowns** (tuned in two rounds of isolated experiments, judged against the photo and the v4 crowns). The crowns no longer read as 'crumpled paper':
  * Back-facing cards: both renderers flip the shading normal of a card seen from behind, so its crown normal pointed into the crown and it rendered near-black: the dark wedges and gaps. The camera never moves, so `wind.build_chunk` reverses the winding of every tree card that faces away from it (same quad, texture and crown normal) and turns near/mid cards seen almost edge-on toward it (`RIM_TAU` 0.4).
  * Outer shell and cap cards of oaks and street trees lie along the crown surface (`trees.CARD_SHELL`), so crowns read as rounded, billowy masses.
  * Light: a warm glow on upper and outer cards (`GLOW_*`, the afterglow seen through and on the leaves) and a static lift with a cooler hue on the shaded side (`wind.SHADE_LIFT`, standing in for light through the leaves, which neither renderer has). Both live in the per-vertex tint, so the browser shows them too.
  * Colour families per tree (`trees.LEAF_FAMILIES`, `FAMILY_WEIGHTS`, `FAMILY_LEVEL`): golden, olive, deep green and grey-green instead of one mid-green; the tree tiles of the atlas are painted `TREE_ATLAS_GAIN` brighter so the instance tints stay at or below 1 (the web's vertex colours are clamped).
  * Photo-match trees box: mean (52, 48, 31) vs photo (51, 47, 30) (v4 46, 42, 29); darkest tenth 25 vs 25 (16); near-black share 6 % vs 5 % (13 %); blurred std 16.0 vs 16.6 (17.5). Rejected in testing: softer atlas leaves (no visible gain) and smoother card shading (no change).
* **Repeatable builds.** Wind phases were seeded from Python's per-process salted `hash()`, so two builds differed slightly in every plant's pose; they now use `zlib.crc32` (two builds render identically within 1 level on < 0.001 % of pixels).
* **Near ground.** Mid-scale contrast in the ground textures (`ground.DETAIL_BOOST`: straw pieces and the gaps between them, asphalt patching; band-pass ×1.9 / ×1.6 / ×1.35 for dirt / asphalt / grass), more mottled asphalt, a dusty dark gutter instead of a pale strip on the near road edge, a dirtier far curb, slightly redder field.

## Field bank and first row

The band between the road and the first row of houses (the part of the photo closest to the person) was rebuilt in isolated experiments, merged, polished and checked by independent reviewers against the photo:

* **Bank.** `terrain.near_field` replaces v4's flat swale: on the right a straw bank rises about 1 m (`BANK_H`) from its toe just past the curb (`BANK_TOE`, 7 m from the road centre line) to a ragged crest about 18.5 m from the centre line (`BANK_CREST`); centre-left the ground dips into a hollow (`HOLLOW`). A low lip runs along the far curb from the houses left of the tile house to the bank (`LIP_*`): its extra rise (`LIP_HIDE`; lower under the left houses, `LIP_HIDE_LEFT`, a little higher at the tile house's foot, `LIP_HIDE_TILE`) hides street 0 and its far sidewalk with the ground itself, not only with straw, because the browser's straw tips are thinner than Cycles' and let a pale line through. It blends back into v4's terrain 180-250 m out in depth (300-400 m in radius toward the sides).
* **Field cover** follows the habitat (`placement.field_habitat`): taller tufts and shade on the crest (`CREST_*`); shorter, lodged straw with little bare soil and paler weathered patches on the bank face (`BANK_FACE_SHORT`, `BANK_BARE`, `BANK_DARK_LIFT`); a paler, more mottled strip on the left (`STRIP_*`); low straw whose top meets the house bases along the lip, from the left houses to the tile house (`SHORT_STRAW`). Cards are seated on the terrain mesh itself, so they no longer float and draw thin black streaks. Each candidate card's random draws are made before the visibility cull, so a terrain edit only changes the cards it hides or reveals; before, every later card re-rolled. The roll (`field_cover` seed 72) was picked from five: in the hero view the tile house's side windows stay clear and no street shows through the hollow; in the photo-match view it gives the closest field colour and left strip.
* **First row.** Lots that fall away over the bank are seated on their own ground (`first_row_seat`, `fill_seat`), with no driveway on the steep ones; the right-hand lots show one-storey backs, as in the photo, and two fill lots close the gaps. Over the bank runs a grey board fence lot by lot: level panels stepping down the slope, darker posts standing proud, plain/shadowbox/lattice/old styles, returns at the ends (`build_scene.build_first_row_fence` and `FENCE_*`, `houses.FENCE_*`); the chain-link is gone. The greenbelt behind the hollow has its own back fences, shaded per lot near the ground's tone, and trees (`build_hollow_fences`, `hollow_trees`).
* **The tile house** on the left is composed like the photo's: a 3.75:12 hip roof, a one-storey hipped wing toward the camera, a tall exterior chimney, a lower gabled projection with a double window, turned corner-on (`HERO_TURN`), its ridge on the photo's row.
* **Paint.** A first-row palette with weathering; garage doors always contrast with their wall; blank side walls get windows and man-doors; Alumawood patio covers are dark enough not to read as white bars; the lots the photo shows with dark roofs (`DARK_ROOF_X` and both fill lots) get dark slate shingles, or a darker weathered tile where the house is tiled (`houses.DARK_ROOF`), and no solar panels.
* **Measured** (photo-match camera, lens on, render vs photo): the right-hand eye-level profile (rows 760-990, x 820-1086) correlates 0.85 with the photo (v4 0.24), with a mean absolute difference of 6.7 levels (v4 14.0); crest / lower bank 68.3 / 75.5 (photo 64.9 / 80.7, v4 73.0 / 69.8); the left strip 78.7 (photo 78.4, v4 74.8); the dry field -5 / -2 / -2 (v4 -12 / -6 / -7).
* **Browser.** House walls in the web export were baked with corners buried under the window surrounds, which came out black and drew grey bands between windows. `export_web` now re-samples those corners inside the face, keeps per-corner tints and adds a second, wider AO term (`HOUSE_SKY_AO`, 6 m) for neighbouring houses and trees.

What v3 changed (hills fitted to the skyline, scrub along the drainage network, bleached straw lot, stop bar and street light, mid-LOD trees, web vegetation AO, exponential haze) is kept; its README is in `v3/README.md` with its sources and previews. v1 (the earlier stylised scene) is kept unchanged in `v1/`.

## Files

| File | What it is |
| --- | --- |
| `sunset-environment.blend` | Editable source scene (Blender 5.3+). All textures are packed. |
| `sunset-environment.glb` | Optimized web scene: meshopt geometry, WebP textures, looping wind clips. |
| `sunset-preview.png` | Cycles render from the website camera (1920×1080). |
| `previews/` | `hero.png`, `match.png` (photo-framed portrait camera), `look-around/` (the four limits of the web look-around), `browser-threejs.png` (the GLB in three.js, captured with `?capture`), `v3-vs-v4-hero.png`, `crowns-before-after.png` (v4 crowns before / after the tree-crown tuning, 2x) and `softness-before-after.png` (2x crops without / with the lens softness), `field-first-row-before-after.png` (the hero view's field and first row: v4 above, now below). All with the lens effects. |
| `v3/` | The previous version's sources, viewer, previews, GLB and README (for comparison and rollback). |
| `textures/` | Generated textures (also packed in the .blend). |
| `src/` | Procedural build scripts (see "Rebuild"). |
| `web/` | Minimal three.js viewer showing how to load, light and animate the GLB. |
| `tools/` | `optimize.mjs` (glTF-Transform step), `compare.py` (skyline rows and per-material colour, render vs photo: `compare.py render.png photo.png out.png`), `mesh_report.mjs` (triangles/bytes per mesh group). |
| `test_environment.py` | GLB checks: structure, wind morphs, materials, budgets. |

## Open in Blender

Open `sunset-environment.blend` in Blender 5.3 or newer. Two cameras are in the
`Cameras` collection:

* **Sunset overlook camera**: the website's view (16:9, 42 mm, eye 1.62 m above the lot).
* **Photo match camera**: the photo's lens and horizon (65 mm portrait), for side-by-side checks.

Press Space to play the 12-second wind loop. F12 renders with Cycles.

Lighting and colour:

* The only light is the sky (`Lavender dusk sky` world). The sun has set.
* The visible sky is the camera-only `Lavender sunset sky dome`, synthesized from the sky in the reference photo, with the high-resolution `Sky detail inset` in front of it over the band the web camera can see.
* The world uses a lighting-only copy of the sky, `sky_light_equirect.png`. Behind the viewer it has the cool Earth's-shadow band under the Belt of Venus, instead of a mirrored second sunset. Overhead it is lifted, like the photo's bright ground.
* A `Light balance` node holds the calibrated per-channel gain.
* View transform: **Standard** (plain sRGB). three.js uses `NoToneMapping`, so the two match. Dusk values sit in the dark range, where a tone curve's toe would strip green.
* Distance haze is the `Aerial haze` compositor group: `0.11 × (1 − exp(−(d − 120 m) / 600 m)) × g(z)`, with the height factor `g(z) = (1 − e^−u) / u`, `u = z / 130 m`, built from the Mist and Position passes. The viewer reproduces it exactly.
* The same compositor group ends in the lens: optical softness, chromatic aberration, veiling glare, vignette and grain (`post.py`, constants `LENS_SOFTEN`, `LENS_CA`, `VEIL`, `VEIL_RADIUS`, `VIGNETTE`, `GRAIN`). `render_previews.py --soften S` overrides the softness for a render.
* Rough natural surfaces use a lowered Principled *Specular IOR Level*: far hills 0, dry grass and straw cards 0.2, leaves 0.15. It exports as `KHR_materials_specular`, so three.js matches. At grazing angles the default specular reflected the bright sky and greyed out the far grass.

### Editing

* Houses, street lights and fences are separate objects. Move, delete or duplicate them freely.
* Trees, shrubs and ground cover are rendered from merged **wind chunks** in the `Vegetation` and `Ground cover` collections, because that is the form the web needs.
  * The individual plants are kept as editable instances in the excluded `Editable instances` collection.
  * To rearrange them, enable that collection, move, add or delete plants, then run `src/rebuild_vegetation.py` (from Blender's Text Editor, or `$BLENDER -b sunset-environment.blend --python src/rebuild_vegetation.py -- --save`).
  * Alternatively, change `src/placement.py` and rebuild the scene.
* Wind: each chunk has shape keys `WindSin`/`WindCos` (sway), and near chunks also have `FlutterSin`/`FlutterCos` (leaves).
  * The keys hold per-plant phase-shifted displacements, so the shared `Wind tree`, `Wind shrub` and `Wind grass` actions make gusts roll across the scene.
  * To change the strength, scale the shape-key data or the action curves.

## Rebuild from source

```bash
npm install                                   # once: three.js + glTF-Transform
BLENDER=/Applications/Blender.app/Contents/MacOS/Blender   # adjust to your install
$BLENDER -b --factory-startup --python src/build_scene.py              # ~30 s (+30 s when textures regenerate) -> sunset-environment.blend
$BLENDER -b sunset-environment.blend --python src/export_web.py        # -> sunset-environment.glb
$BLENDER -b sunset-environment.blend --python src/render_previews.py -- --views hero,match --scale 100 --samples 192 --lens on
python3 -m unittest test_environment.py
```

| Module | Role |
| --- | --- |
| `src/build_scene.py` | Orchestrates the build; calibration constants (`LIGHT_GAIN`, `EARTH_SHADOW`, `ZENITH_GAIN`, `HILL_SPECULAR`, `MID_TREE_DIST`, `WEB_GROUND_SRGB`), ground tints, road-paint tints. |
| `src/terrain.py` | Height field: lot, road bed, the near field's bank, crest, hollow and lip (`near_field`, `BANK_*`, `HOLLOW*`, `LIP_*`), neighbourhood rise, hills. `S` stretches the far landscape to the photo's depth; `RISE_T0`/`RISE_POW` shape the hill faces (steep upper faces, low valley); `FOOT_A`/`foot_weight` lift the foothills the houses climb; `FOLD_GAIN` deepens the ravines on the open upper face; `skyline_fit` is the crest correction measured against the photo's skyline. |
| `src/layout.py` | Camera-centred polar terrain meshes, the road (with coplanar paint and gutter faces), and the painted far-hill texture: grass with baked relief (`relief_grid`, `RELIEF_*`, `HILL_TINT`), scrub strokes along the main drainage lines, oak woodland in the big ravines and above the houses, scattered oaks, yards where houses stand (`suburb_mask`). |
| `src/placement.py` | Streets (valley + `HILL_STREETS`), houses, trees, shrubs and ground cover positions (deterministic); `hood_limit_height`/`hood_edge_y`/`lw_top` bound the subdivision and the woodland belt above it; `XFAR_DIST` picks the hillside house LOD. |
| `src/sky.py` | Sky dome texture synthesized from the photo's sky, and the world. |
| `src/sky_detail.py` | The high-resolution sky inset over the viewable band (texture and mesh). |
| `src/houses.py` | Procedural California houses with near/mid/far/xfar LODs, plus street props. |
| `src/trees.py` | Procedural trees and shrubs (near/mid/far/xfar LODs) with wind attributes; crown shell orientation (`CARD_SHELL`), glow tint (`GLOW_*`), per-tree colour families (`LEAF_FAMILIES`, `FAMILY_LEVEL`, `TREE_ATLAS_GAIN`). |
| `src/ground.py` | Ground materials and scatterable ground cover. |
| `src/wind.py` | Merges plant instances into wind chunks with phase-shifted shape keys / glTF morph targets; view-aware tree cards for the fixed camera (`VIEW_CAMERA`, `RIM_TAU`) and the shaded-side lift (`SHADE_LIFT`). |
| `src/rebuild_vegetation.py` | Rebuilds the wind chunks after editing the plant instances. |
| `src/post.py` | Aerial haze with its height falloff, and the lens (compositor); the same numbers ship to the web viewer. |
| `src/export_web.py` | Merges static meshes, bakes soft AO into vertex colour (WebGL has no GI), including crown self-occlusion for the vegetation chunks (`VEG_AO`, `COVER_AO`), drops house faces turned away from the fixed camera, exports and optimizes the GLB. |

The generated textures in `textures/` are reused when present. The sky is
synthesized from the sky area of the reference photo; `textures/sky_photo_exemplar.png`
is the cached sky-only crop (the person is masked out), so the sky can be
regenerated without the photo.

## Use on the website

`web/main.js` is a complete, commented example. Run it with `npm run serve`
and open http://localhost:5178/web/ (`?debug` shows fps, draw calls and
triangles). The essentials:

```js
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';

renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.NoToneMapping;          // = Blender "Standard"

const gltf = await new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).loadAsync('sunset-environment.glb');
scene.add(gltf.scene);
const camera = gltf.cameras[0];                       // "Sunset overlook camera"

const mixer = new THREE.AnimationMixer(gltf.scene);   // wind: three 12 s seamless loops
gltf.animations.forEach((clip) => mixer.clipAction(clip).play());
// each frame: mixer.update(delta)
```

Five details matter for the look, and all are in `web/main.js`:

1. **Image-based light from the sky.** The sky dome mesh (`Lavender_sunset_sky_dome`) is unlit with a custom UV mapping. The viewer renders it into a PMREM cube with a small shader that applies the same light balance, Earth's shadow and zenith gains as Blender's world. Those numbers ship in the dome's `userData` (glTF extras). The `Sky_detail_inset` mesh is drawn just after the dome, without fog or depth writes.
2. **Haze.** `scene.fog` uses `haze_near`, `haze_scale`, `haze_max`, `haze_hscale`, `haze_z0` and `haze_color_srgb` from the same extras. Stock three.js fog uses a smoothstep on depth and mixes after sRGB encoding. The viewer therefore overrides the fog chunks with Blender's curve and height factor, mixed in linear light by camera distance and world height. The chunk works both on screen (sRGB output) and in the lens's render target (linear output; three.js also hands `fogColor` over in the pass's output space). It is set before the first frame compiles.
3. **Lens.** The scene renders into a 4× MSAA sRGB render target; a quarter-resolution Gaussian blur feeds the veiling glare, and one full-screen pass applies the softness (3×3 bilinear taps sized so the blur matches Blender's in CSS pixels at any pixel ratio, and scaled down when the browser upscales the canvas), chromatic aberration, veil, vignette and grain, with the `lens_*` numbers from the extras (`?nolens` turns it off). Grain-free fine detail matches Cycles within about 10 %.
4. **Foliage** uses alpha-test cut-outs. Keep `antialias: true` (and MSAA in the render target) and set `material.alphaToCoverage = true` for soft edges. The viewer lowers the alpha cut-off (`Foliage` 0.32, `Ground cover` 0.3), so mipmapped cards keep their coverage at a distance. It also turns on anisotropic filtering for the ground seen at grazing angles.
5. **Lower hemisphere.** The PMREM scene puts a straw-coloured disc under the sky (`ground_srgb` in the dome extras), so canopies and walls get the warm bounce that Cycles computes from the lit ground.

In the hero view (1920×1080, pixel ratio 1, lens on) the browser matches Cycles within 2 sRGB levels on sky, hill, road, tree crowns and the first-row walls and roofs (`HOUSE_SKY_AO`; before it the walls were 10-18 brighter) and within 5 on the field bank. The low straw of the left strip and in front of the tile house is 5-8 brighter (it was within 2 with the taller straw it replaced; probably its small cards keep fewer dark gaps under alpha-to-coverage, not yet tested), the second-row houses across the hollow 9-11 brighter, the board fence over the right bank 2-6 darker, the houses behind it 4 brighter, the shaded ground behind the hero oak 8-11 brighter and the lot 6 brighter.

The viewer also adds subtle pointer look-around (±14° yaw, ±4.5° pitch; drag on
touch screens), the range the scene was built and checked for. It keeps the
horizontal framing on portrait screens and caps the pixel ratio at 1.5.

## Performance

Measured on the shipped `sunset-environment.glb`:

| | |
| --- | --- |
| File size | 37.4 MB (24.5 MB with Brotli q9) |
| Triangles | about 1.25M in the file and drawn from the hero camera (budget 1.4M) |
| Draw calls | 81 (scene + lens passes; `renderer.info` in the viewer) |
| Meshes / materials / textures | 32 / 25 / 31 (WebP; sky dome, sky inset and hill textures 4096 wide, others ≤ 2048); one texture under the test's limit of 32 |
| Wind | 3 clips (`Wind tree`, `Wind shrub`, `Wind grass`), 12 s seamless loops of morph weights |
| GPU time | about 4 ms per frame at 1920×1080, pixel ratio 1.5 (2880×1620 buffer; Apple M5 Pro, ANGLE Metal; timer-query median of 24 frames, lens included; the softness taps cost no measurable time; v3 2.2 ms; measured before the field and first-row rebuild, which added about 5 % triangles: 1.20M -> 1.25M) |

How the budget is spent:

* Trees: near, mid and far LODs. The first row's yard trees (within 200 m of the view centre) use the near LOD, because they are the largest trees on screen. Other trees within 450 m (`MID_TREE_DIST`) use the mid LOD (≤ 1,800 triangles, a quarter of it branches), about 190 trees; the far LOD's few large mass cards read as faceted planes at that range. Hillside trees beyond 1.25 km use the 64-triangle xfar LOD. Trees are about 690k of the triangles.
* Houses: near, mid, far and xfar LODs at 165 m, 700 m and 1.25 km; faces turned away from the camera are dropped at export. About 1,780 houses in 223k triangles.
* Ground cover: thinned with distance.
* Static meshes: merged per distance band.
* Distant vegetation: no morph targets.
* Mid-distance vegetation: sway only.

For phones, the cheapest wins are:

* KTX2/Basis textures (`gltf-transform etc1s`/`uastc`, which needs the KTX-Software `toktx` tool). They cut texture VRAM, about 350 MB uncompressed with mipmaps, by 4-8×.
* Pixel ratio 1.
* Hiding the `Ground cover mid` chunks.
* Setting `MID_TREE_DIST` to 300 (about −200k triangles, slightly coarser canopies in the second and third rows).

Serve the GLB with Brotli or gzip. meshopt data compresses about 40% further in transit.

## Checks

```bash
python3 -m unittest test_environment.py
```

The tests check:

* GLB container integrity, including meshopt fallback buffers.
* The required node names, camera and wind clips.
* Wind clips drive morph weights (2 or 4 targets).
* The sky is unlit.
* Foliage is alpha MASK and double-sided.
* No alpha blending.
* Triangle, file and texture budgets.
