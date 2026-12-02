"""Assemble Kyle: build every module into one scene, rig it, check it, then ship the .blend and the GLB.

$BLENDER -b --factory-startup --python-exit-code 1 --python src/build_character.py -- \
        [--no-export] [--previews] [--skip hair,hoodie] [--no-bake] [--uncalibrated] [--allow-degraded]
(= npm run build -- [flags])

INPUTS (everything else is generated; a clean tree with only these builds - see the opt-in test
`KM_CLEAN_BOOTSTRAP=1 python3 -m unittest test_kylemodel.CleanBootstrap`, npm run check:bootstrap):
* src/, tools/optimize.mjs (+ node_modules: @gltf-transform, meshoptimizer, sharp), package.json
* reference/kyle-reference.png (the photo the build reads: a lossless decode of the original
  kyle-reference.webp; the build checks that both hold the same pixels), reference/landmarks.json,
  reference/masks/{skin,hair,hoodie,tee,face,person}.png
* textures/env_sky_light_equirect.png: NOT generated here. A snapshot of the sunset environment's sky
  light (../sunset-environment/textures/sky_light_equirect.png, identical bytes when copied on 2026-11-27):
  the subject light, the skin/hair delighting and the ?noenv viewer all use it. The build warns when the
  environment's copy has changed since, and fails when the snapshot x common.ENV_LIGHT_GAIN no longer gives
  common.ENV_E_FRONT on a camera-facing normal (within 1 %).
* calibration/skin_correction.npz, calibration/material_gains.json: the browser colour calibration
  (tools/calibrate.py). Missing files fail the build unless --uncalibrated (which also ignores existing
  ones); their sha256 go into the GLB extras ('calibration').

Steps
1. head.py (KM_Head + KM_Lashes, blink shape keys + arc correctives), then eyes.py, hoodie.py, hair.py,
   hair_shell.py - each module's build() creates its objects in this scene. The Skin material is created
   before its textures exist (face_texture bakes them in the assembled scene). In every baking build it starts
   from 8x8 placeholders written to build/placeholders/ (never to textures/), which the bake's textures then
   replace: the Cycles AO bake depends on the images the Skin material holds, so starting from the previous
   build's textures made a warm build differ from a clean one. A placeholder left at the end fails the build.
2. Albedo convention: every character material is calibrated under the SUBJECT light
   (common.setup_subject_world: the environment's sky x SUBJECT_GAIN). Modules that were calibrated under
   the plain environment light (common.setup_preview_world) declare ``CALIBRATED_UNDER = 'environment'``.
   Each material is converted here ONCE, together with its web calibration gain (calibration/
   material_gains.json): base colour x ENV_E_FRONT x gain, in linear light, written once as X_subject.png
   (a gain of exactly 1 is skipped; a subject-calibrated material without a gain is left alone). Specular
   level and clear coat scale with the light factor only (the gains are albedo-only).
3. Head AO bake -> face_texture.bake (head_basecolor.png, head_orm.png: R occlusion, G roughness; the ORM
   is always wired: roughness from G, glTF occlusion from R), vertex AO on the hoodie and tee, eye occlusion
   + catchlight (eye_extras.py). The bake runs with common.SKIN_CORRECTION replaced by a path that records
   being read: a bake that never reads it (so --uncalibrated could not hide it and extras.calibration would
   not describe it) fails the build.
4. Armature KM_Rig from common.skeleton(); every mesh gets an Armature modifier and is parented to it; the
   modules' vertex groups carry the weights (unweighted vertices: the head bone for everything on the
   head, an eye's own bone for the eyeballs, else the chest).
5. Root extras (glTF extras on KM_Rig and the scene) for the viewer: photo_origin_world, photo_camera,
   subject_gain, env_light_gain, morphs (each target with its weighting rule: blink_*_mid = 4w(1-w) of
   blink_*), eye_mid, web_contract (what a consumer must do: KyleCharacter.prepare; tools/optimize.mjs sets
   its alpha_cutoff on the materials), calibration (sha256), build (inputs, sources, steps, strict, degraded).
6. DEGRADED STEPS FAIL THE BUILD: common.STRICT is set (unless --allow-degraded), so a module that falls back
   instead of doing its job (common.degraded) raises DegradedError. A fallback whose error a module swallowed
   is still listed in common.DEGRADED, which is checked before the bakes and before staging. The list goes to
   the log and to extras.build.degraded (with --allow-degraded the build ships with it recorded).
7. FAILURES STOP THE BUILD: a failing module, bake or extra, a missing input or a placeholder texture
   is collected; the build then exits 1 before writing anything outside build/ (the failed scene is
   kept as build/kylemodel.failed.blend). Otherwise it stages build/kylemodel.blend, exports
   build/kylemodel.staged.raw.glb (skins + morph targets + morph normals, no modifiers applied, so the
   shape keys survive), runs tools/optimize.mjs -> build/kylemodel.glb, runs the contract tests
   (test_kylemodel.py) on the staged files, and only then os.replace()s kylemodel.glb and
   kylemodel.blend into place (and the raw export to build/kylemodel.raw.glb, which therefore always
   belongs to the shipped GLB). --skip and --no-export stage only (the shipped files are never replaced
   by a partial build). Any uncaught exception exits 1 too (with or without --python-exit-code).
   Exit 2: the build shipped, but --previews failed afterwards.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import eye_extras as EX  # noqa: E402

RAW_GLB = C.BUILD_DIR / 'kylemodel.raw.glb'          # the raw export of the SHIPPED GLB (the tests read it)
STAGE_RAW = C.BUILD_DIR / 'kylemodel.staged.raw.glb'  # this run's raw export, moved to RAW_GLB when it ships
STAGE_GLB = C.BUILD_DIR / 'kylemodel.glb'            # optimized + checked here, then moved into place
STAGE_BLEND = C.BUILD_DIR / 'kylemodel.blend'
FAILED_BLEND = C.BUILD_DIR / 'kylemodel.failed.blend'
PLACEHOLDER_DIR = C.BUILD_DIR / 'placeholders'       # the Skin's starting textures (see step 1)
OUT_GLB = C.ROOT / 'kylemodel.glb'
BLEND = C.ROOT / 'kylemodel.blend'
ENV_SKY = 'env_sky_light_equirect.png'
ENV_SKY_SOURCE = C.ROOT.parent / 'sunset-environment' / 'textures' / 'sky_light_equirect.png'
MASKS = ('skin', 'hair', 'hoodie', 'tee', 'face', 'person')
MODULES = ('eyes', 'hoodie', 'hair', 'hair_shell')   # order matters: see main()
# Skin textures written by face_texture.bake, which needs the assembled scene (hood, hair): until then the
# Skin material shows neutral placeholders (linear-ish grey base colour; ORM = occlusion 1, roughness 0.5)
HEAD_TEXTURES = {'head_basecolor.png': (0.5, 0.5, 0.5), 'head_orm.png': (1.0, 0.5, 0.0)}
PLACEHOLDER_PX = 8
BLINK_MID_RULE = '4*w*(1-w)'                        # web/character.js weights blink_*_mid like this
# The light check: E/pi of the environment light (sky snapshot x ENV_LIGHT_GAIN, straw ground below the horizon)
# on the camera-facing normal must be common.ENV_E_FRONT within LIGHT_TOL. The normal is -Y (Kyle faces -Y), the
# convention ENV_E_FRONT and the viewer's light check use: tilted 0.8 deg down onto the optical axis it reads 1.3-1.7 %
# lower (more of the darker ground).
FRONT_NORMAL = (0.0, -1.0, 0.0)
LIGHT_TOL = 0.01
# What a consumer of the GLB must do (scene + KM_Rig extras 'web_contract'). tools/optimize.mjs writes alpha_cutoff
# onto those materials (glTF alphaCutoff), so a viewer that skips prepare() still cuts the hair cards where the
# site does; prepare() adds the subject light and draws the coverage materials alpha-blended.
WEB_CONTRACT = {
    'prepare': 'web/character.js KyleCharacter.prepare',
    'subject_light': 'environment IBL x subject_gain',
    'coverage_materials': [C.MAT_LASH],
    'alpha_cutoff': {C.MAT_HAIR: 0.3},
    'note': ('required: without KyleCharacter.prepare(gltf, {renderer, makeIBL, environmentGain}) the character is '
             'lit by the plain environment (about 4x too dark: no subject light) and the coverage materials are '
             'cut out at their alphaCutoff instead of blended; alpha_cutoff is already set on those materials'),
}
# Everything the build executes, hashed into extras.build.sources (same sources + same inputs = same GLB bytes)
SOURCE_GLOBS = ('src/*.py', 'tools/optimize.mjs', 'package.json')
TOOLCHAIN = ('@gltf-transform/core', '@gltf-transform/functions', '@gltf-transform/extensions', 'meshoptimizer',
             'ndarray-pixels/node_modules/sharp')

FAILURES: list[tuple[str, str]] = []
STEP_NOTES: dict[str, str] = {}


def log(msg, t0=[time.time()]):
    print(f'[build {time.time() - t0[0]:6.1f}s] {msg}', flush=True)


def fail(step, err):
    """Record a failure (the build goes on to report everything, then exits 1 without shipping)."""
    FAILURES.append((step, str(err)))
    log(f'!! {step} failed: {err}')


def parse_args():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    ap = argparse.ArgumentParser(prog='build_character.py')
    ap.add_argument('--no-export', action='store_true', help='build and stage build/kylemodel.blend only (ships nothing)')
    ap.add_argument('--previews', action='store_true', help='render the Cycles previews after a successful build')
    ap.add_argument('--skip', default='', help=f'comma list of modules to leave out ({",".join(MODULES)}); stages only')
    ap.add_argument('--no-bake', action='store_true', help='reuse textures/head_basecolor.png + head_orm.png (no AO bake)')
    ap.add_argument('--uncalibrated', action='store_true',
                    help='build without calibration/ (also when it exists), e.g. before tools/calibrate.py --reset')
    ap.add_argument('--allow-degraded', action='store_true',
                    help='ship even when a module fell back (common.degraded); the fallbacks are recorded in '
                         'extras.build.degraded (overrides KM_STRICT=1)')
    a = ap.parse_args(argv)
    a.argv = argv
    return a


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def rel(path):
    try:
        return str(Path(path).resolve().relative_to(C.ROOT))
    except ValueError:
        return str(path)


# ----------------------------------------------------------------------------- inputs
def image_size(path):
    inp = C.oiio.ImageInput.open(str(path))
    if inp is None:
        return 0, 0
    try:
        s = inp.spec()
        return s.width, s.height
    finally:
        inp.close()


def is_placeholder(path):
    path = Path(path)
    return (not path.exists()) or max(image_size(path)) <= 2 * PLACEHOLDER_PX


def light_check():
    """E/pi of the environment light the character is calibrated against (face_texture.env_radiance: the sky
    snapshot x common.ENV_LIGHT_GAIN above the horizon, the straw ground below) on the camera-facing normal.
    Returns (E/pi per channel, the largest relative deviation from common.ENV_E_FRONT)."""
    import face_texture as FT
    d, L, dw = FT.env_radiance()
    cos = np.clip(d @ np.asarray(FRONT_NORMAL, float), 0.0, None)
    e = np.einsum('hw,hwc,hw->c', cos, L, dw) / math.pi
    return e, float(np.max(np.abs(e / np.asarray(C.ENV_E_FRONT, float) - 1.0)))


def read_material_gains(args):
    """calibration/material_gains.json -> {material: [r, g, b]} ({} with --uncalibrated)."""
    if args.uncalibrated or not C.MATERIAL_GAINS.exists():
        return {}
    try:
        raw = json.loads(C.MATERIAL_GAINS.read_text())
        gains = {str(k): [float(x) for x in v] for k, v in raw.items()}
        bad = sorted(k for k, v in gains.items() if len(v) != 3 or not all(0.0 < x < 10.0 for x in v))
        if bad:
            raise ValueError(f'not three positive gains: {bad}')
        return gains
    except (OSError, ValueError, TypeError, AttributeError) as e:
        fail('calibration', f'{rel(C.MATERIAL_GAINS)} unreadable: {e}')
        return {}


def preflight(args):
    """Every input the build reads, checked before 45 s of work: a clear message instead of a traceback."""
    need = [C.PHOTO, C.LANDMARKS] + [C.MASK_DIR / f'{m}.png' for m in MASKS]
    for p in need:
        if not p.exists():
            fail('inputs', f'{rel(p)} is missing')
    # the build reads the PNG; the WebP is the original photo: they must be the same pixels, or replacing
    # the original would silently change nothing
    original = C.PHOTO.with_suffix('.webp')
    if C.PHOTO.exists() and original.exists():
        a, b = C.read_image(original)[..., :3], C.read_image(C.PHOTO)[..., :3]
        if a.shape != b.shape or float(np.abs(a - b).max()) > 1.5 / 255:
            fail('inputs', f'{rel(C.PHOTO)} (what the build reads) is not the pixels of {rel(original)} (the original '
                           f'photo): regenerate the PNG from it (and the landmarks and masks if the photo changed)')
    sky = C.TEX_DIR / ENV_SKY
    if not sky.exists():
        fail('inputs', f'textures/{ENV_SKY} is missing: it is an input, not generated - copy it from '
                       f'{ENV_SKY_SOURCE} (the sunset environment\'s sky light)')
    else:
        if ENV_SKY_SOURCE.exists() and sha256(ENV_SKY_SOURCE) != sha256(sky):
            log(f'WARNING: {ENV_SKY_SOURCE} differs from textures/{ENV_SKY}: the environment\'s sky light changed since '
                f'it was copied; the character is lit and calibrated with the copy')
        # the subject gain (1 / ENV_E_FRONT), the delighting (ENV_LIGHT_GAIN) and the GLB extras must describe the
        # same light: recompute the front irradiance from the snapshot
        try:
            e, dev = light_check()
            msg = (f'E/pi on the camera-facing normal (sky snapshot x ENV_LIGHT_GAIN {list(C.ENV_LIGHT_GAIN)}, ground '
                   f'included) {np.round(e, 4).tolist()} vs common.ENV_E_FRONT {list(C.ENV_E_FRONT)}: max deviation '
                   f'{dev * 100:.2f} %')
            if dev > LIGHT_TOL:
                fail('light constants', f'{msg} (> {LIGHT_TOL * 100:.0f} %): update common.ENV_E_FRONT to the measured '
                                        f'values (SUBJECT_GAIN follows), or restore the snapshot / ENV_LIGHT_GAIN')
            else:
                log(f'light check: {msg}')
                STEP_NOTES['light_check'] = f'E/pi front {np.round(e, 4).tolist()} vs ENV_E_FRONT: max {dev * 100:.2f} %'
        except Exception as ex:          # noqa: BLE001 - reported, and the build fails
            traceback.print_exc()
            fail('light constants', f'could not compute the front irradiance from textures/{ENV_SKY}: {ex}')
    if not args.uncalibrated:
        for p in (C.SKIN_CORRECTION, C.MATERIAL_GAINS):
            if not p.exists():
                fail('calibration', f'{rel(p)} is missing: restore it (tools/calibrate.py writes it) or pass '
                                    f'--uncalibrated to build without the browser colour calibration')
    if args.no_bake and args.uncalibrated:
        fail('arguments', '--uncalibrated with --no-bake would keep the skin correction baked into the reused '
                          'head_basecolor.png: build without --no-bake')
    if args.no_bake:
        # reuse only what the shipped build baked: a partial (--skip) or failed run, or face_texture.py on its
        # own, rewrites textures/head_*.png from an incomplete scene (AO without the hair or hood)
        shipped = shipped_extras().get('build', {}).get('head_textures', {})
        if not shipped:
            log(f'WARNING: --no-bake: {OUT_GLB.name} records no head textures; reusing textures/head_*.png unchecked')
        for name in HEAD_TEXTURES:
            p = C.tex_path(name)
            if is_placeholder(p):
                fail('inputs', f'--no-bake needs a baked textures/{name} (missing or a placeholder): build without --no-bake')
            elif shipped and shipped.get(name) != sha256(p):
                fail('inputs', f'--no-bake: textures/{name} is not the one {OUT_GLB.name} was built with (rewritten by a '
                               f'partial or failed run, or face_texture.py on its own): build without --no-bake')
    if not args.no_export:
        if shutil.which('node') is None:
            fail('inputs', 'node is not on PATH (tools/optimize.mjs)')
        if not (C.ROOT / 'node_modules' / '@gltf-transform' / 'core').exists():
            fail('inputs', 'node_modules/@gltf-transform is missing (npm install in kylemodel/)')


def sources_record():
    """sha256 over the code the build runs (src/*.py, tools/optimize.mjs, package.json) and the versions of the
    optimizer's packages: with the same inputs and flags, the same record means the same GLB bytes."""
    files = sorted({p for g in SOURCE_GLOBS for p in C.ROOT.glob(g) if p.is_file()}, key=lambda p: rel(p))
    versions = {}
    for pkg in TOOLCHAIN:
        try:
            versions[pkg.split('node_modules/')[-1]] = json.loads((C.ROOT / 'node_modules' / pkg / 'package.json').read_text())['version']
        except (OSError, ValueError, KeyError):
            versions[pkg.split('node_modules/')[-1]] = 'missing'
    h = hashlib.sha256()
    for p in files:
        h.update(f'{rel(p)}\0{sha256(p)}\n'.encode())
    for k in sorted(versions):
        h.update(f'{k}\0{versions[k]}\n'.encode())
    return {'sha256': h.hexdigest(), 'files': len(files), 'toolchain': versions}


# ----------------------------------------------------------------------------- skin textures
def skin_texture_sources(no_bake):
    """The files the Skin material starts from: the reused textures/head_*.png with --no-bake, else the 8x8
    placeholders in build/placeholders/ (rewritten every time: the same start for a warm and a clean build)."""
    if no_bake:
        return {name: name for name in HEAD_TEXTURES}
    out = {}
    for name, rgb in HEAD_TEXTURES.items():
        p = PLACEHOLDER_DIR / name
        C.save_png(p, np.ones((PLACEHOLDER_PX, PLACEHOLDER_PX, 3)) * np.asarray(rgb, float))
        out[name] = str(p)
    log(f'skin: starts from the {PLACEHOLDER_PX}x{PLACEHOLDER_PX} placeholders in {rel(PLACEHOLDER_DIR)}/ until the bake')
    return out


def _in_placeholder_dir(path):
    try:
        return Path(path).resolve().parent == PLACEHOLDER_DIR.resolve()
    except OSError:
        return False


def use_baked_head_textures():
    """Point the Skin's placeholder images at the baked textures/head_*.png (the same image datablocks, so the
    GLB's image names stay head_basecolor / head_orm)."""
    done = []
    for img in bpy.data.images:
        if not img.filepath:
            continue
        p = Path(bpy.path.abspath(img.filepath))
        if p.name in HEAD_TEXTURES and _in_placeholder_dir(p):
            img.filepath = str(C.tex_path(p.name))
            img.reload()
            done.append(p.name)
    return sorted(done)


def skin_placeholders_left(mat):
    """Image textures of the material that still read a placeholder (a file in build/placeholders/, or none)."""
    left = []
    for n in mat.node_tree.nodes:
        if n.type == 'TEX_IMAGE' and n.image is not None:
            fp = bpy.path.abspath(n.image.filepath) if n.image.filepath else ''
            if not fp or _in_placeholder_dir(fp):
                left.append(f'{n.image.name} ({rel(fp) if fp else "no file"})')
    return left


class _ReadProbe(type(Path())):
    """A path that records being consulted (exists / os.fspath / str / open), for the skin-correction check."""
    hits: list = []

    def exists(self, *a, **k):
        _ReadProbe.hits.append('exists')
        return super().exists(*a, **k)

    def __fspath__(self):
        _ReadProbe.hits.append('fspath')
        return super().__fspath__()

    def __str__(self):
        _ReadProbe.hits.append('str')
        return super().__str__()

    def open(self, *a, **k):
        _ReadProbe.hits.append('open')
        return super().open(*a, **k)


@contextlib.contextmanager
def skin_correction_for_bake(uncalibrated):
    """face_texture.bake reads common.SKIN_CORRECTION when it runs: give it a path that records the read (the
    calibration file, or with --uncalibrated a missing one, which hides the correction)."""
    saved = C.SKIN_CORRECTION
    target = (C.CALIB_DIR / '__ignored_by_--uncalibrated__.npz') if uncalibrated else saved
    _ReadProbe.hits.clear()
    C.SKIN_CORRECTION = _ReadProbe(str(target))
    try:
        yield
    finally:
        C.SKIN_CORRECTION = saved


def calibration_record(args):
    """GLB extras 'calibration': which calibration files this build applied (sha256), or a marker."""
    if args.uncalibrated:
        return 'uncalibrated (--uncalibrated)'
    out = {}
    for key, p in (('skin_correction', C.SKIN_CORRECTION), ('material_gains', C.MATERIAL_GAINS)):
        out[key] = {'file': rel(p), 'sha256': sha256(p)}
    out['skin_correction']['applied'] = 'face_texture.bake'
    out['material_gains']['applied'] = 'build_character (base colour gains, with the env -> subject conversion)'
    if args.no_bake:
        # the reused skin texture (checked to be the shipped build's) carries that build's skin correction: keep
        # its record, so the contract test flags a skin correction that changed since (rebuild without --no-bake)
        prev = shipped_extras().get('calibration')
        if isinstance(prev, dict) and isinstance(prev.get('skin_correction'), dict):
            out['skin_correction'] = dict(prev['skin_correction'])
            out['skin_correction']['applied'] = 'face_texture.bake of the previous build (head_basecolor.png reused: --no-bake)'
        else:
            out['skin_correction']['applied'] = 'unknown: --no-bake reused head_basecolor.png from an earlier bake'
    return out


# ----------------------------------------------------------------------------- albedo conversion
SUBJECT_WRITTEN: dict[str, list] = {}      # textures/X_subject.png -> the factor it was written with


def convert_material(mat, albedo, light=None):
    """Multiply a material's base colour by `albedo` (linear, per channel): constant colours directly, image
    textures through ONE converted copy textures/X_subject.png (alpha kept). `light` (the env -> subject factor,
    or None) also scales the specular level and the clear coat: the subject light is ~4x the environment light,
    and sky reflections must stay at the level they were calibrated at (dark hair and fleece go grey otherwise).
    Metals scale through their base colour (= specular colour). Returns whether anything changed."""
    if mat is None or mat.node_tree is None:
        return False
    bsdf = next((n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
    if bsdf is None:
        return False
    sock = bsdf.inputs['Base Color']
    factor = np.asarray(albedo, float)
    done = False
    # follow the link back to an image (directly or through a vertex-colour multiply)
    stack = [lk.from_node for lk in sock.links]
    seen = set()
    while stack:
        n = stack.pop()
        if n.name in seen:
            continue
        seen.add(n.name)
        if n.type == 'TEX_IMAGE' and n.image is not None and n.image.colorspace_settings.name == 'sRGB':
            src = Path(bpy.path.abspath(n.image.filepath)) if n.image.filepath else None
            if src is not None and src.exists():
                dst = C.tex_path(src.stem + '_subject.png')
                prev = SUBJECT_WRITTEN.get(str(dst))
                if prev is not None and not np.allclose(prev, factor, rtol=0, atol=1e-12):
                    # a texture shared with a material converted by another factor (e.g. one with a web gain): its own copy
                    safe = ''.join(ch if ch.isalnum() else '_' for ch in mat.name).lower()
                    dst = C.tex_path(f'{src.stem}_subject_{safe}.png')
                    prev = SUBJECT_WRITTEN.get(str(dst))
                if prev is None:
                    arr = C.read_image(src)
                    rgb = C.linear_to_srgb(C.srgb_to_linear(arr[..., :3]) * factor)
                    C.save_png(dst, np.concatenate([rgb, arr[..., 3:]], -1) if arr.shape[2] > 3 else rgb)
                    SUBJECT_WRITTEN[str(dst)] = factor.tolist()
                n.image = C.load_image(str(dst), 'sRGB')
                done = True
        else:
            for inp in n.inputs:
                if inp.type == 'RGBA' and not inp.is_linked and n.type in ('MIX', 'MIX_RGB'):
                    v = np.array(inp.default_value[:3])
                    if np.all(v < 0.999):        # a constant colour operand (not the factor=1 white)
                        inp.default_value = (*(v * factor), inp.default_value[3])
                        done = True
                for lk in inp.links:
                    stack.append(lk.from_node)
    if not sock.links:
        v = np.array(sock.default_value[:3])
        sock.default_value = (*(v * factor), sock.default_value[3])
        done = True
    if light is not None:
        k = float(np.mean(light))
        if bsdf.inputs['Metallic'].default_value < 0.5 and not bsdf.inputs['Metallic'].is_linked:
            sl = bsdf.inputs['Specular IOR Level']
            if not sl.is_linked:
                sl.default_value = float(sl.default_value * k)
        # the eyes' clear coat (tear film) reflects the 4x light too: scale it the same way, or the
        # cornea's sky reflection washes the iris out (no lid occlusion on an IBL in three.js)
        cw = bsdf.inputs.get('Coat Weight')
        if cw is not None and not cw.is_linked and cw.default_value > 0:
            cw.default_value = float(min(1.0, cw.default_value * k * 0.42))   # ships ~0.10 (eyes review)
    return done


GAINS_SEEN: set[str] = set()


def to_subject(mat, calibrated_under, gains):
    """The one conversion of a material: the env -> subject light factor (its module is CALIBRATED_UNDER
    'environment' and did not flag the material km_subject_converted) times its web calibration gain.
    Returns a note for the log ('' when nothing was done)."""
    if mat is None:
        return ''
    light = C.ENV_E_FRONT if (calibrated_under == 'environment' and not mat.get('km_subject_converted')) else None
    g = gains.get(mat.name)
    if g is not None:
        GAINS_SEEN.add(mat.name)
    gain = None if (g is None or mat.get('km_web_gain') or all(x == 1.0 for x in g)) else np.asarray(g, float)
    if light is None and gain is None:
        return ''
    albedo = (np.asarray(light, float) if light is not None else np.ones(3)) * (gain if gain is not None else np.ones(3))
    convert_material(mat, albedo, light)
    if light is not None:
        mat['km_subject_converted'] = True
    if gain is not None:
        mat['km_web_gain'] = True
    return (f'{mat.name}' + (' x ENV_E_FRONT' if light is not None else '')
            + (f' x web gain {np.round(gain, 3).tolist()}' if gain is not None else ''))


# ----------------------------------------------------------------------------- AO bake
def bake_head_ao(head_obj, size=1024, distance=0.15, samples=128):
    """Cycles AO of the head (UVMap) with every other object as an occluder -> textures/head_ao.png."""
    scene = bpy.context.scene
    prev_engine = scene.render.engine
    scene.render.engine = 'CYCLES'
    C.enable_gpu()
    scene.cycles.samples = samples
    if scene.world is None:
        scene.world = bpy.data.worlds.new('KM bake world')
    scene.world.light_settings.distance = distance
    img = bpy.data.images.get('KM head AO') or bpy.data.images.new('KM head AO', size, size, alpha=False)
    mat = head_obj.data.materials[0]
    nt = mat.node_tree
    node = nt.nodes.new('ShaderNodeTexImage')
    node.image = img
    uvn = nt.nodes.new('ShaderNodeUVMap'); uvn.uv_map = 'UVMap'
    nt.links.new(uvn.outputs['UV'], node.inputs['Vector'])
    nt.nodes.active = node
    head_obj.data.uv_layers.active = head_obj.data.uv_layers['UVMap']
    bpy.ops.object.select_all(action='DESELECT')
    head_obj.select_set(True)
    bpy.context.view_layer.objects.active = head_obj
    kb = head_obj.data.shape_keys.key_blocks if head_obj.data.shape_keys else []
    for k in kb:
        if k.name != 'Basis':
            k.value = 0.0
    bpy.ops.object.bake(type='AO', margin=8, use_clear=True)
    path = C.tex_path('head_ao.png')
    img.filepath_raw = str(path)
    img.file_format = 'PNG'
    img.save()
    nt.nodes.remove(node)
    nt.nodes.remove(uvn)
    scene.render.engine = prev_engine
    log(f'head AO baked -> {path.name}')
    return path


# ----------------------------------------------------------------------------- vertex AO (clothing)
def bake_vertex_ao(objs, distance=C.VERTEX_AO[1], samples=C.VERTEX_AO[0], strength=C.VERTEX_AO[2]):
    """Cycles AO per vertex (colour attribute 'AO') multiplied into each object's base colour: the hood
    cavities, the hood's underside and the folds stay dark in three.js, whose IBL has no occlusion
    (tiling fabric textures cannot carry baked AO)."""
    scene = bpy.context.scene
    prev = scene.render.engine
    scene.render.engine = 'CYCLES'
    C.enable_gpu()
    scene.cycles.samples = samples
    if scene.world is None:
        scene.world = bpy.data.worlds.new('KM bake world')
    scene.world.light_settings.distance = distance
    scene.render.bake.target = 'VERTEX_COLORS'
    done = []
    for o in objs:
        if o is None or o.type != 'MESH':
            raise RuntimeError(f'vertex AO: object missing ({[getattr(x, "name", None) for x in objs]})')
        me = o.data
        attr = me.color_attributes.get('AO') or me.color_attributes.new(name='AO', type='BYTE_COLOR', domain='POINT')
        me.color_attributes.active_color = attr
        bpy.ops.object.select_all(action='DESELECT')
        o.select_set(True)
        bpy.context.view_layer.objects.active = o
        bpy.ops.object.bake(type='AO', use_clear=True)
        n = len(attr.data)
        col = np.zeros(n * 4, np.float32)
        attr.data.foreach_get('color', col)
        col = col.reshape(-1, 4)
        ao = 1.0 - strength * (1.0 - col[:, 0])
        col[:, :3] = ao[:, None]
        col[:, 3] = 1.0
        # the fleece's chroma tint (hoodie.TINT_ATTR, per vertex RGB multiplier of the diffuse colour)
        tint_attr = me.color_attributes.get(C.FLEECE_TINT_ATTR)
        if tint_attr is not None:
            tint = np.zeros(n * 4, np.float32)
            tint_attr.data.foreach_get('color', tint)
            col[:, :3] *= tint.reshape(-1, 4)[:, :3]
            me.color_attributes.remove(tint_attr)
            me.color_attributes.active_color = attr
        attr.data.foreach_set('color', col.ravel())
        for slot in o.material_slots:
            mat = slot.material
            if mat is None or mat.get('km_vertex_ao'):
                continue
            nt = mat.node_tree
            bsdf = next((n_ for n_ in nt.nodes if n_.type == 'BSDF_PRINCIPLED'), None)
            if bsdf is None:
                continue
            base = bsdf.inputs['Base Color']
            vc = nt.nodes.new('ShaderNodeVertexColor'); vc.layer_name = 'AO'
            mix = nt.nodes.new('ShaderNodeMix'); mix.data_type = 'RGBA'; mix.blend_type = 'MULTIPLY'
            mix.inputs['Factor'].default_value = 1.0
            if base.links:
                nt.links.new(base.links[0].from_socket, mix.inputs['A'])
            else:
                mix.inputs['A'].default_value = base.default_value
            nt.links.new(vc.outputs['Color'], mix.inputs['B'])
            nt.links.new(mix.outputs['Result'], base)
            mat['km_vertex_ao'] = True
        done.append(f'{o.name} (mean {ao.mean():.2f})')
    scene.render.engine = prev
    log('vertex AO: ' + ', '.join(done))
    return [o.name for o in objs]


# ----------------------------------------------------------------------------- occlusion maps
def gltf_settings_group():
    """The node group the glTF exporter reads extra outputs from (Occlusion)."""
    ng = bpy.data.node_groups.get('glTF Material Output')
    if ng is None:
        ng = bpy.data.node_groups.new('glTF Material Output', 'ShaderNodeTree')
        ng.interface.new_socket(name='Occlusion', in_out='INPUT', socket_type='NodeSocketFloat')
    return ng


def attach_occlusion(mat, tex_path):
    nt = mat.node_tree
    out = next(n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL')
    grp = nt.nodes.new('ShaderNodeGroup')
    grp.node_tree = gltf_settings_group()
    grp.location = (out.location.x, out.location.y - 250)
    img = nt.nodes.new('ShaderNodeTexImage')
    img.image = C.load_image(str(tex_path), 'Non-Color')
    sep = nt.nodes.new('ShaderNodeSeparateColor')
    nt.links.new(img.outputs['Color'], sep.inputs['Color'])
    nt.links.new(sep.outputs['Red'], grp.inputs['Occlusion'])


# ----------------------------------------------------------------------------- rig
def build_rig(col):
    sk = C.skeleton()
    arm = bpy.data.armatures.new(C.OBJ_RIG)
    rig = bpy.data.objects.new(C.OBJ_RIG, arm)
    col.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode='EDIT')
    eb = arm.edit_bones
    for name, (h, t, parent) in sk.items():
        b = eb.new(name)
        b.head = tuple(h)
        b.tail = tuple(t)
        b.use_deform = name != C.BONE_ROOT
    for name, (h, t, parent) in sk.items():
        if parent:
            eb[name].parent = eb[parent]
            eb[name].use_connect = bool(np.allclose(np.array(eb[parent].tail), np.array(h), atol=1e-6))
    # deterministic rolls: up vector toward -Y (face) for the spine chain, +Z for limbs
    bpy.ops.object.mode_set(mode='OBJECT')
    arm.display_type = 'STICK'
    return rig


HEAD_BOUND = (C.OBJ_HEAD, C.OBJ_LASHES, C.OBJ_HAIR, C.OBJ_HAIR_CAP, C.OBJ_HAIR_SHELL)
OWN_BONE = {C.OBJ_EYE_L: C.BONE_EYE_L, C.OBJ_EYE_R: C.BONE_EYE_R}


def fallback_bone(obj, bones):
    """Bone for vertices without any deform weight: an eyeball's own bone (eyes.py weights the whole
    eyeball to it, so a stray vertex stays on the rigid ball and turns with the gaze), the head for
    everything else on the head (skin, lashes, hair cards, cap, shell, and any future hair / brow /
    lash / eye part), the chest for the clothing."""
    own = OWN_BONE.get(obj.name)
    if own in bones:
        return own
    if obj.name in HEAD_BOUND or any(k in obj.name for k in ('Hair', 'Eye', 'Lash', 'Brow', 'Head')):
        return C.BONE_HEAD
    return C.BONE_CHEST


def skin(obj, rig):
    if obj.type != 'MESH':
        return
    obj.parent = rig
    mod = obj.modifiers.new('Armature', 'ARMATURE')
    mod.object = rig
    # ensure every vertex has some weight (unweighted vertices would stay at rest)
    groups = {vg.index: vg.name for vg in obj.vertex_groups}
    bones = set(rig.data.bones.keys())
    fallback = fallback_bone(obj, bones)
    if not any(n in bones for n in groups.values()):
        vg = obj.vertex_groups.get(fallback) or obj.vertex_groups.new(name=fallback)
        vg.add(list(range(len(obj.data.vertices))), 1.0, 'REPLACE')
        log(f'  WARNING {obj.name}: no bone groups, bound to {fallback}')
        return
    unweighted = [v.index for v in obj.data.vertices if not any(groups.get(g.group) in bones and g.weight > 1e-4 for g in v.groups)]
    if unweighted:
        vg = obj.vertex_groups.get(fallback) or obj.vertex_groups.new(name=fallback)
        vg.add(unweighted, 1.0, 'ADD')
        log(f'  WARNING {obj.name}: {len(unweighted)} unweighted verts -> {fallback}')


# ----------------------------------------------------------------------------- extras
def morph_contract(objs):
    """GLB extras 'morphs': every shape key the export carries, with how to drive it (from the scene's
    actual shape keys, so a new or renamed target cannot go undocumented)."""
    meshes = {}
    for o in objs:
        if getattr(o, 'type', None) == 'MESH' and o.data.shape_keys:
            for kb in o.data.shape_keys.key_blocks[1:]:
                meshes.setdefault(kb.name, []).append(o.name)
    out = {}
    for base, eye in ((C.MORPH_BLINK_L, "Kyle's left eye (+X)"), (C.MORPH_BLINK_R, "Kyle's right eye (-X)")):
        if base in meshes:
            out[base] = {'weight': 'w', 'range': [0.0, 1.0], 'meshes': sorted(meshes[base]),
                         'note': f'blink: {eye} closes fully at w = 1'}
        mid = base + '_mid'
        if mid in meshes:
            out[mid] = {'of': base, 'weight': BLINK_MID_RULE, 'meshes': sorted(meshes[mid]),
                        'note': f'arc corrective of {base}, never set on its own: weight 4*w*(1-w) where w is the '
                                f'weight of {base}. A morph moves each vertex in a straight line, so halfway through a '
                                f'blink the lid would cut into the cornea; this target puts it back on its arc.'}
    for name in sorted(meshes):
        if name not in out:
            out[name] = {'weight': 'free', 'meshes': sorted(meshes[name])}
            log(f'WARNING: shape key {name} has no weighting rule in the GLB extras (morphs)')
    return out


# ----------------------------------------------------------------------------- degraded steps
def check_degraded(where):
    """Under STRICT every recorded fallback fails the build, also one whose DegradedError a module caught."""
    if C.DEGRADED and C.STRICT and not any(s == 'degraded' for s, _ in FAILURES):
        fail('degraded', f'{len(C.DEGRADED)} module fallback(s) {where}: ' + '; '.join(C.DEGRADED)
             + ' (fix the module, or build with --allow-degraded to ship them recorded in extras.build.degraded)')


# ----------------------------------------------------------------------------- staging
def run_contract_tests():
    """test_kylemodel.py on the staged GLB (+ the raw export), with Blender's own python (stdlib only)."""
    env = {k: v for k, v in os.environ.items() if not k.startswith('KM_')}
    env.update(KM_GLB=str(STAGE_GLB), KM_RAW_GLB=str(STAGE_RAW))
    r = subprocess.run([sys.executable, '-m', 'unittest', 'test_kylemodel'], cwd=str(C.ROOT), env=env,
                       capture_output=True, text=True)
    print((r.stdout + r.stderr)[-6000:], flush=True)
    return r.returncode == 0


def save_blend(path):
    bpy.ops.file.pack_all()
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True, copy=True)


def abort(stage_note=''):
    if C.DEGRADED:
        log(f'!! degraded steps ({len(C.DEGRADED)}): ' + '; '.join(C.DEGRADED))
    log(f'!! BUILD FAILED ({len(FAILURES)}): ' + '; '.join(f'{s}: {e}' for s, e in FAILURES))
    log(f'!! {OUT_GLB.name} and {BLEND.name} were NOT touched{stage_note}')
    return 1


def abort_with_scene():
    note = ''
    with contextlib.suppress(Exception):
        bpy.ops.wm.save_as_mainfile(filepath=str(FAILED_BLEND), compress=True, copy=True)
        note = f'; the failed scene is in {rel(FAILED_BLEND)}'
    return abort(note)


def shipped_extras():
    """Root extras of the shipped kylemodel.glb ({} when missing or unreadable)."""
    try:
        raw = OUT_GLB.read_bytes()
        n = int.from_bytes(raw[12:16], 'little')
        doc = json.loads(raw[20:20 + n])
        return doc.get('scenes', [{}])[0].get('extras', {})
    except (OSError, ValueError, IndexError):
        return {}


# ----------------------------------------------------------------------------- main
def main():
    args = parse_args()
    # module fallbacks (common.degraded) raise unless --allow-degraded (which overrides KM_STRICT=1)
    C.STRICT = not args.allow_degraded
    if args.allow_degraded:
        log('WARNING: --allow-degraded: module fallbacks (common.degraded) do not stop the build; they ship recorded '
            'in extras.build.degraded' + (' (overrides KM_STRICT=1)' if os.environ.get('KM_STRICT') == '1' else ''))
    skip = set(s for s in args.skip.split(',') if s)
    unknown = skip - set(MODULES)
    if unknown:
        fail('arguments', f'--skip {",".join(sorted(unknown))}: not a module ({",".join(MODULES)})')
    partial = bool(skip) or args.no_export
    preflight(args)
    gains = read_material_gains(args)
    if FAILURES:
        return abort()
    if args.uncalibrated:
        log('WARNING: --uncalibrated: calibration/ is ignored (skin correction, material gains)')
    calibration = calibration_record(args)
    steps = {}
    C.BUILD_DIR.mkdir(parents=True, exist_ok=True)
    skin_tex = skin_texture_sources(args.no_bake)

    C.reset_scene()
    scene = bpy.context.scene
    col = C.collection('Kyle')
    built = {}

    import head as HD
    res = HD.build(col)                    # no head, no character: an exception here aborts (exit 1)
    head_obj = res[C.OBJ_HEAD]
    hb = res['_builder']
    built.update({k: v for k, v in res.items() if not k.startswith('_')})
    log(f'head: {len(head_obj.data.vertices)} verts')
    # the ORM is always wired (G roughness here, R occlusion below)
    skin_mat = C.pbr_material(C.MAT_SKIN, base_color_tex=skin_tex['head_basecolor.png'], roughness=0.52,
                              specular_level=0.42, subsurface=0.12, subsurface_radius=(1.0, 0.35, 0.2),
                              subsurface_scale=0.004, uv_map='UVMap', roughness_tex=skin_tex['head_orm.png'])
    head_obj.data.materials[0] = skin_mat
    pu = head_obj.data.uv_layers.get('PhotoUV')
    if pu is not None:
        head_obj.data.uv_layers.remove(pu)

    def apply_head_pose(objs):
        """Hair rides on the posed scalp: rotate it with the head's photo pose about the eye midpoint."""
        em = np.asarray(C.spec()['eye_mid'])
        Pm = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)      # head frame -> character frame axes
        M = Pm @ HD.R_POSE @ Pm.T
        for o in objs.values():
            if getattr(o, 'type', None) != 'MESH':
                continue
            n = len(o.data.vertices)
            co = np.zeros(n * 3); o.data.vertices.foreach_get('co', co)
            co = co.reshape(-1, 3)
            Xw = np.asarray(o.matrix_world) @ np.c_[co, np.ones(n)].T
            Xw = Xw[:3].T
            Xw = em + (Xw - em) @ M.T
            inv = np.linalg.inv(np.asarray(o.matrix_world))
            local = (inv @ np.c_[Xw, np.ones(n)].T)[:3].T
            o.data.vertices.foreach_set('co', local.astype(np.float32).ravel())
            o.data.update()

    # hoodie before hair: the hair can clip against the hood; hair_shell last: it is grown from the
    # posed cards and fitted between the head and the hood
    for mod_name in MODULES:
        if mod_name in skip:
            log(f'{mod_name}: skipped')
            steps[mod_name] = 'skipped'
            continue
        try:
            m = importlib.import_module(mod_name)
            objs = m.build(col)
            objs = {k: v for k, v in (objs or {}).items() if hasattr(v, 'type')}
            if not objs:
                raise RuntimeError('build() returned no objects')
            st = getattr(m.build, 'stats', None)
            if st:       # hair: ears_from should be KM_Head and hood KM_Hoodie in this assembled build
                log(f'{mod_name} stats: {st}')
            if mod_name == 'hair':
                apply_head_pose(objs)
            built.update(objs)
            calib = getattr(m, 'CALIBRATED_UNDER', 'environment')
            mats = sorted({s.material for o in objs.values() if o.type == 'MESH' for s in o.material_slots if s.material},
                          key=lambda x: x.name)
            notes = [n for n in (to_subject(mat, calib, gains) for mat in mats) if n]
            log(f'{mod_name}: {list(objs)} (calibrated under {calib}; converted: {", ".join(notes) or "none"})')
            steps[mod_name] = 'ok'
        except Exception as e:  # keep building the other modules to report every broken one, then fail
            traceback.print_exc()
            fail(mod_name, f'{type(e).__name__}: {e}' if isinstance(e, C.DegradedError) else e)
            steps[mod_name] = 'FAILED'
    # web calibration gains of materials that no module converted (none today): the gain alone
    for mat in sorted(bpy.data.materials, key=lambda x: x.name):
        if mat.name in gains and mat.name not in GAINS_SEEN:
            note = to_subject(mat, 'subject', gains)
            if note:
                log(f'web calibration: {note}')
    stale = sorted(k for k, v in gains.items() if k not in GAINS_SEEN and not all(x == 1.0 for x in v))
    if stale and 'FAILED' not in steps.values():
        msg = f'{rel(C.MATERIAL_GAINS)} has gains for materials this build does not have: {stale}'
        if skip:
            log(f'WARNING: {msg} (--skip {",".join(sorted(skip))})')
        else:
            fail('calibration', f'{msg}: recalibrate, or remove them')
    check_degraded('in the modules')
    if FAILURES:            # stop before the bakes: they would rewrite textures/head_*.png from an incomplete scene
        return abort_with_scene()

    # the head's skin texture, with ambient occlusion from everything around it (hood, hair, ears)
    if args.no_bake:
        log('head texture: reusing textures/head_basecolor.png + head_orm.png (--no-bake)')
        steps['head_texture'] = 'reused (--no-bake)'
    else:
        try:
            import face_texture as FT
            ao_path = bake_head_ao(head_obj)
            with skin_correction_for_bake(args.uncalibrated):
                FT.bake(hb, ao_image=ao_path)
            if not _ReadProbe.hits:
                fail('skin calibration', 'face_texture.bake did not read common.SKIN_CORRECTION while it ran (it must read '
                                         'it at call time): --uncalibrated cannot hide the skin correction, and '
                                         'extras.calibration may not describe what the bake applied')
            swapped = use_baked_head_textures()
            if sorted(swapped) != sorted(HEAD_TEXTURES):
                raise RuntimeError(f'the Skin placeholders were not replaced by the baked textures (replaced: {swapped})')
            steps['head_texture'] = 'baked'
            log(f'head texture baked; the Skin now uses textures/{", textures/".join(swapped)}')
        except Exception as e:
            traceback.print_exc()
            fail('head texture bake', e)
            steps['head_texture'] = 'FAILED'
    # the ORM's red channel is the occlusion: the glTF occlusion map (also with --no-bake)
    orm = C.tex_path('head_orm.png')
    if orm.exists():
        attach_occlusion(skin_mat, orm)
        steps['skin_occlusion_map'] = 'head_orm.png (R)'
        log('skin: head_orm.png -> roughness (G) + glTF occlusion map (R)')
    else:
        fail('skin occlusion map', 'textures/head_orm.png is missing')

    if 'hoodie' not in skip:
        try:
            steps['vertex_ao'] = bake_vertex_ao([bpy.data.objects.get(C.OBJ_HOODIE), bpy.data.objects.get(C.OBJ_TEE)])
        except Exception as e:
            traceback.print_exc()
            fail('vertex AO', e)

    eye_mat = bpy.data.materials.get(C.MAT_EYE)
    if 'eyes' not in skip:
        try:
            if eye_mat is None:
                raise RuntimeError(f'material {C.MAT_EYE} missing')
            attach_occlusion(eye_mat, EX.eye_occlusion(hb))
            steps['eye_occlusion_map'] = 'eyes_occlusion.png'
            EX.add_catchlight(eye_mat)
            steps['eye_catchlight'] = 'painted'
            log('eye occlusion texture attached (glTF occlusion) + catchlight')
        except Exception as e:
            traceback.print_exc()
            fail('eye occlusion / catchlight', e)

    # objects must live in the Kyle collection (modules may have used the scene collection)
    for o in list(built.values()):
        if hasattr(o, 'users_collection') and col not in o.users_collection:
            for c in o.users_collection:
                c.objects.unlink(o)
            col.objects.link(o)

    rig = build_rig(col)
    for o in built.values():
        if getattr(o, 'type', None) == 'MESH':
            skin(o, rig)
    log('rigged: ' + ', '.join(sorted(o.name for o in built.values())))

    check_degraded('during the build')
    steps.update(STEP_NOTES)
    # extras for the viewer (dicts become ID property groups -> JSON objects in glTF extras)
    extras = {
        'photo_origin_world': [float(v) for v in C.CHAR_ORIGIN_WORLD],
        'photo_camera': {'location': [float(v) for v in C.CAM_WORLD], 'pitch_deg': C.CAM_PITCH_DEG, 'lens_mm': C.CAM_LENS_MM,
                         'sensor_mm': C.CAM_SENSOR_MM, 'sensor_fit': 'VERTICAL', 'width': C.IMG_W, 'height': C.IMG_H},
        'subject_gain': [float(v) for v in C.SUBJECT_GAIN],
        'env_light_gain': [float(v) for v in C.ENV_LIGHT_GAIN],
        'morphs': morph_contract(built.values()),
        'eye_mid': [float(v) for v in C.spec()['eye_mid']],
        'units': 'metres; Blender Z-up character frame (glTF +Y up), character faces +Z in three.js',
        'web_contract': WEB_CONTRACT,
        'calibration': calibration,
        'build': {
            'script': 'src/build_character.py', 'blender': bpy.app.version_string,
            'flags': ' '.join(a for a in args.argv if a != '--previews') or 'none',   # what shaped this GLB
            'inputs': {**{k: {'file': rel(p), 'sha256': sha256(p)} for k, p in
                          (('photo', C.PHOTO), ('landmarks', C.LANDMARKS), ('sky_light', C.TEX_DIR / ENV_SKY))},
                       'masks': {'file': f'reference/masks/{{{",".join(MASKS)}}}.png',
                                 'sha256': hashlib.sha256(''.join(sha256(C.MASK_DIR / f'{m}.png') for m in MASKS).encode()).hexdigest()}},
            'sources': sources_record(),
            'steps': {k: (', '.join(v) if isinstance(v, list) else v) for k, v in steps.items()},
            'strict': bool(C.STRICT),
            'degraded': list(C.DEGRADED),
            # what --no-bake would reuse: it warns when textures/ no longer holds these
            'head_textures': {name: sha256(C.tex_path(name)) for name in HEAD_TEXTURES if C.tex_path(name).exists()},
        },
    }
    for k, v in extras.items():
        rig[k] = v
        scene[k] = v
    log(f'degraded steps: {"; ".join(C.DEGRADED) if C.DEGRADED else "none"} (strict: {C.STRICT})')

    # triangle report
    tris = {}
    for o in built.values():
        if getattr(o, 'type', None) == 'MESH':
            o.data.calc_loop_triangles()
            tris[o.name] = len(o.data.loop_triangles)
    log('triangles: ' + ', '.join(f'{k} {v}' for k, v in sorted(tris.items())) + f' | total {sum(tris.values())}')

    # a placeholder must never ship (it would be a grey, unoccluded skin)
    for name in HEAD_TEXTURES:
        if is_placeholder(C.tex_path(name)):
            fail('head textures', f'textures/{name} is still the 8x8 placeholder (the bake did not replace it)')
    left = skin_placeholders_left(skin_mat)
    if left:
        fail('head textures', f'the Skin material still holds placeholder images: {left}')

    if FAILURES:
        return abort_with_scene()

    save_blend(STAGE_BLEND)
    log(f'staged {rel(STAGE_BLEND)}')
    if args.no_export:
        log(f'--no-export: staged only; {OUT_GLB.name} and {BLEND.name} untouched')
        return 0

    bpy.ops.object.select_all(action='DESELECT')
    bpy.ops.export_scene.gltf(
        filepath=str(STAGE_RAW), export_format='GLB', use_selection=False, export_yup=True,
        export_apply=False, export_skins=True, export_morph=True, export_morph_normal=True,
        export_morph_tangent=False, export_animations=False, export_extras=True, export_cameras=False,
        export_lights=False, export_texcoords=True, export_normals=True, export_tangents=False,
        export_image_format='AUTO')
    log(f'exported {rel(STAGE_RAW)} ({STAGE_RAW.stat().st_size / 1e6:.1f} MB)')
    with contextlib.suppress(FileNotFoundError):
        STAGE_GLB.unlink()
    r = subprocess.run(['node', str(C.ROOT / 'tools' / 'optimize.mjs'), str(STAGE_RAW), str(STAGE_GLB)],
                       cwd=str(C.ROOT), capture_output=True, text=True)
    print(r.stdout[-3500:], r.stderr[-3000:], flush=True)
    if r.returncode != 0 or not STAGE_GLB.exists():
        fail('optimize', f'tools/optimize.mjs exited {r.returncode}')
        return abort(f'; the raw export is {rel(STAGE_RAW)}')
    log(f'optimized -> {rel(STAGE_GLB)}')

    if partial:
        log(f'partial build (--skip {",".join(sorted(skip))}): staged in build/ only; contract tests not run; '
            f'{OUT_GLB.name} and {BLEND.name} untouched')
        return 0
    if not run_contract_tests():
        fail('contract tests', 'test_kylemodel.py failed on the staged GLB (output above)')
        return abort(f'; the staged files are {rel(STAGE_GLB)} and {rel(STAGE_BLEND)}')
    os.replace(STAGE_GLB, OUT_GLB)
    os.replace(STAGE_BLEND, BLEND)
    os.replace(STAGE_RAW, RAW_GLB)          # build/kylemodel.raw.glb always belongs to the shipped GLB
    log(f'BUILD OK: shipped {OUT_GLB.name} ({OUT_GLB.stat().st_size / 1e6:.2f} MB, sha256 {sha256(OUT_GLB)[:12]}) and '
        f'{BLEND.name} (raw export: {rel(RAW_GLB)})')

    if args.previews:
        try:
            import render_previews as RP
            RP.render_all()
        except Exception as e:          # after shipping: say so (the __main__ handler would claim nothing shipped)
            traceback.print_exc()
            log(f'!! previews failed ({e}); the build itself SHIPPED: {OUT_GLB.name} and {BLEND.name} are in place')
            return 2
    return 0


if __name__ == '__main__':
    try:
        code = main()
    except Exception:                       # e.g. head.py (or its common.degraded under STRICT): nothing was shipped
        traceback.print_exc()
        exc = sys.exc_info()[1]
        FAILURES.append(('degraded' if isinstance(exc, C.DegradedError) else 'uncaught exception', str(exc)))
        code = abort()
    sys.stdout.flush()
    sys.stderr.flush()
    sys.exit(code)
