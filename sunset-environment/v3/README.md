# Lavender sunset environment (v3, photoreal)

A 3D recreation of the background of the reference photo: the pink-lavender
afterglow sky, dark-brown dry East Bay hills with scrub in every gully and oak
woodland on their lower slopes, a neighbourhood of stucco/tile and
sided houses at their foot, half-hidden by yard trees, an asphalt road with a street light and
a painted stop bar, a patchy dry grass field, and the raised, straw-covered lot
where the viewer stands. The person in the photo is not part of the scene.

The layout is a believable reconstruction, not a survey of the real place. It
was tuned against the photo with `tools/compare.py` through the photo-matched
camera, measuring each material in its own box in the photo and in the render
(the v2 boxes partly sampled sky and the person's hoodie):

* Skyline: within 4 px (0.1°) of the photo at every column either side of the person; summit 6.2° above the horizon, a saddle on its left, the right shoulder falling to 3.6°.
* The neighbourhood's roofline sits about 3.5° above the horizon, as in the photo, so the open hill face shows above it.
* Colour, sRGB levels (render minus photo):

| Material | v3 | v2 |
| --- | --- | --- |
| Sky (top, horizon band) | within 4 | within 4 |
| Hill faces | -2 to +3 | -8 to +15 |
| Yard trees | -6 to -1 | -18 to -9 |
| Stucco wall | +4, -2, -8 | -2, -11, -28 |
| Dry field | -12 to -6 | -16 to -2 |
| Road | -6 to -1 | -7 to -2 |
| Lot (straw) | -2 to +6 | -47 to -15 |

* The v2 column was measured with the same boxes on the v2 render. Its skyline sat 14-51 px higher, so its hill boxes partly sample houses.
* Texture contrast: the hill faces are smoother than the photo (value std 5-6 vs 7-8) and the yard trees more contrasty (19 vs 15).
* Known differences (from an independent review of v3): the photo's houses climb the lower third of the hill, here the subdivision stays on the valley floor with woodland above it; the photo's hills show more light/shade relief; the photo's road widens into an intersection on the left; the photo is softly defocused beyond the road.

What changed in v3:

* Hills: steeper upper faces (`terrain.RISE_T0/RISE_POW`) and a crest fitted to the photo's skyline (`terrain.skyline_fit`). Darker, browner grass. Scrub painted along the D8 drainage network, with oak woodland in the big ravines and on the lower hill. No specular on the far grass: a grazing-angle sky sheen had washed the scrub out.
* Light and air: slightly cooler overhead light, a bluer Earth's-shadow band. The distance haze now builds up quickly over the first kilometre (`post.py`), so far roofs and trees soften toward lavender as in the photo; the hills keep about 10%.
* Lot: brighter, bleached straw; shrub contact shadows no longer darken it; smaller saplings, more low green weeds, tan (not white) dead stalks.
* Field: redder straw, patchy cover with soil between the tufts that runs down to the curb, low specular.
* Road: a stop bar and lane line at the left edge of the photo frame (coplanar paint faces in the road ribbon), a dusty gutter pan on the near edge, a weathered far curb, mottled asphalt. The street light stands where the photo's does (right edge of the frame): 7.4 m, dark steel, straight arm.
* Houses: cool white and light-grey stucco instead of cream.
* Trees: lighter olive foliage. Trees within 450 m use the mid LOD (leaf-cluster cards) instead of the far LOD's large mass cards, which read as faceted planes.
* Web: crown self-occlusion baked into the vegetation chunks, a straw-coloured lower hemisphere for the image-based light, low foliage specular, lower alpha cut-offs for leaves and straw, anisotropic filtering, and the new haze curve. In the hero view, the browser matches Cycles within 4 sRGB levels on sky, hill, trees, field and road. Walls and lot are within 6, and tile roofs within 8.

v1 (the earlier stylised scene) is kept unchanged in `v1/`.

## Files

| File | What it is |
| --- | --- |
| `sunset-environment.blend` | Editable source scene (Blender 5.3+). All textures are packed. |
| `sunset-environment.glb` | Optimized web scene: meshopt geometry, WebP textures, looping wind clips. |
| `sunset-preview.png` | Cycles render from the website camera (1920×1080). |
| `previews/` | `hero.png`, `match.png` (photo-framed portrait camera), `look-around/` (the four limits of the web look-around), `browser-threejs.png` (the GLB in three.js). |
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
* The visible sky is the camera-only `Lavender sunset sky dome`, synthesized from the sky in the reference photo.
* The world uses a lighting-only copy of the sky, `sky_light_equirect.png`. Behind the viewer it has the cool Earth's-shadow band under the Belt of Venus, instead of a mirrored second sunset. Overhead it is lifted, like the photo's bright ground.
* A `Light balance` node holds the calibrated per-channel gain.
* View transform: **Standard** (plain sRGB). three.js uses `NoToneMapping`, so the two match. Dusk values sit in the dark range, where a tone curve's toe would strip green.
* Distance haze is the `Aerial haze` compositor group: `0.10 × (1 − exp(−(d − 120 m) / 600 m))`, built from the Mist pass. The viewer reproduces it exactly.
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
$BLENDER -b sunset-environment.blend --python src/render_previews.py -- --views hero,match --scale 100 --samples 192
python3 -m unittest test_environment.py
```

| Module | Role |
| --- | --- |
| `src/build_scene.py` | Orchestrates the build; calibration constants (`LIGHT_GAIN`, `EARTH_SHADOW`, `ZENITH_GAIN`, `HILL_SPECULAR`, `MID_TREE_DIST`, `WEB_GROUND_SRGB`), ground tints, road-paint tints. |
| `src/terrain.py` | Height field: lot, road bed, field swale, neighbourhood rise, hills. `S` stretches the far landscape to the photo's depth; `RISE_T0`/`RISE_POW` shape the hill faces (steep upper faces, low valley); `skyline_fit` is the crest correction measured against the photo's skyline. |
| `src/layout.py` | Camera-centred polar terrain meshes, the road (with coplanar paint and gutter faces), and the painted far-hill texture: dark-brown grass, scrub strokes along the D8 drainage network, oak woodland in the big ravines and on the lower hill, scattered oaks. |
| `src/placement.py` | Streets, houses, trees, shrubs and ground cover positions (deterministic); `hood_edge_y`/`lw_top` bound the subdivision and the lower-hill woodland. |
| `src/sky.py` | Sky dome texture synthesized from the photo's sky, and the world. |
| `src/houses.py` | Procedural California houses with LODs, plus street props. |
| `src/trees.py` | Procedural trees and shrubs (near/mid/far LODs) with wind attributes. |
| `src/ground.py` | Ground materials and scatterable ground cover. |
| `src/wind.py` | Turns wind attributes into phase-shifted shape keys / glTF morph targets. |
| `src/rebuild_vegetation.py` | Rebuilds the wind chunks after editing the plant instances. |
| `src/post.py` | Aerial haze (compositor) parameters. |
| `src/export_web.py` | Merges static meshes, bakes soft AO into vertex colour (WebGL has no GI), including crown self-occlusion for the vegetation chunks (`VEG_AO`, `COVER_AO`), exports and optimizes the GLB. |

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

Four details matter for the look, and all are in `web/main.js`:

1. **Image-based light from the sky.** The sky dome mesh (`Lavender_sunset_sky_dome`) is unlit with a custom UV mapping. The viewer renders it into a PMREM cube with a small shader that applies the same light balance, Earth's shadow and zenith gains as Blender's world. Those numbers ship in the dome's `userData` (glTF extras).
2. **Haze.** `scene.fog` uses `haze_near`, `haze_scale`, `haze_max` and `haze_color_srgb` from the same extras. Stock three.js fog uses a smoothstep on depth and mixes after sRGB encoding. The viewer therefore overrides the `fog_vertex`/`fog_fragment` chunks with Blender's curve, `haze_max × (1 − exp(−(d − near) / scale))`, mixed in linear light by camera distance. It sets the chunk before the first frame compiles.
3. **Foliage** uses alpha-test cut-outs. Keep `antialias: true` and set `material.alphaToCoverage = true` for soft edges. The viewer lowers the alpha cut-off (`Foliage` 0.32, `Ground cover` 0.4), so mipmapped cards keep their coverage at a distance. It also turns on anisotropic filtering for the ground seen at grazing angles.
4. **Lower hemisphere.** The PMREM scene puts a straw-coloured disc under the sky (`ground_srgb` in the dome extras), so canopies and walls get the warm bounce that Cycles computes from the lit ground.

The viewer also adds subtle pointer look-around (±14° yaw, ±4.5° pitch; drag on
touch screens), the range the scene was built and checked for. It keeps the
horizontal framing on portrait screens and caps the pixel ratio at 1.5.

## Performance

Measured on the shipped `sunset-environment.glb`:

| | |
| --- | --- |
| File size | 34.2 MB (20.4 MB with Brotli q9) |
| Triangles | about 1.16M in the file and drawn from the hero camera (budget 1.4M) |
| Draw calls | 82 |
| Meshes / materials / textures | 33 / 25 / 31 (WebP; sky and hill textures 4096×2048, others ≤ 2048) |
| Wind | 3 clips (`Wind tree`, `Wind shrub`, `Wind grass`), 12 s seamless loops of morph weights |
| GPU time | about 2.2 ms per frame at 1920×1080, pixel ratio 1.5 (2880×1620 buffer; Apple M5 Pro, ANGLE Metal; timer-query median of 20 frames) |

How the budget is spent:

* Trees: near, mid and far LODs. The first row's yard trees (within 200 m of the view centre) use the near LOD, because they are the largest trees on screen. Other trees within 450 m (`MID_TREE_DIST`) use the mid LOD (≤ 1,800 triangles, a quarter of it branches), about 180 trees; the far LOD's few large mass cards read as faceted planes at that range. Trees are about 610k of the triangles.
* Houses: near, mid and far LODs at 165 m and 700 m.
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
