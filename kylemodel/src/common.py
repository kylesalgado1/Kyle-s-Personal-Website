"""Shared conventions, the photo camera and helpers for the Kyle character build.

Every module in ``kylemodel/src`` imports this file (inside Blender 5.3, or with
Blender's bundled python for the numpy-only parts). It fixes units, frames, names
and the photo camera so that the separately built parts (head, eyes, hair,
hoodie, rig) fit together and export cleanly to one glTF for three.js.

FRAMES AND UNITS
----------------
* Metres, Blender Z-up.
* **World** = the sunset-environment world: the photo camera ("Photo match camera")
  stands at (0, 0, 1.62), looks along +Y, pitched 0.8 deg up, 65 mm on a 36 mm sensor
  fitted to the 1448 px height of the 1086x1448 portrait photo (f = 2614 px).
* **Character frame** (what every module builds in, and what the GLB stores) =
  world translated by ``-CHAR_ORIGIN_WORLD``: origin on the ground under the body's
  plumb line, the character faces -Y (toward the camera), +X is Kyle's LEFT
  (photo right), +Z up. Blender's ``.L`` names are +X.
* In the photo, R = Kyle's right = photo LEFT = -X; L = Kyle's left = photo RIGHT = +X.
* glTF/three.js: Blender (x, y, z) -> three (x, z, -y). The character faces +Z in
  three.js; the viewer places the root at ``CHAR_ORIGIN_WORLD`` (three: (0.010, 0, -1.400)).

SCALE
-----
The photo fixes shape up to scale; scale comes from an assumed interpupillary
distance (``IPD_M``, converged on the lens at 1.31 m). Everything metric (eye centres,
head size, where Kyle stands) follows from that and the camera.

NAMES (contract with web/character.js)
--------------------------------------
Objects, bones, shape keys and materials use the constants below. The viewer finds
them by name, so keep them stable.

MATERIALS
---------
glTF-exportable only: one Principled BSDF fed by image textures (base colour,
optional normal map, optional ORM), optional vertex-colour multiply, alpha MASK
(Alpha -> Math ROUND) for cards. No alpha blending (three.js sorts badly), with one
exception: web/character.js draws the lashes as alpha-blended coverage (thin strands
shrink below a pixel at the photo framing, where a cut-out loses them). Hair cards use
alpha-test + alphaToCoverage like the environment's foliage.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np

try:  # inside Blender
    import bpy  # noqa: F401
    HAVE_BPY = True
except ImportError:  # Blender's bundled python3.13 on its own (numpy + OIIO)
    HAVE_BPY = False

try:
    import OpenImageIO as oiio
except ImportError:  # pragma: no cover
    oiio = None

# ----------------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]           # kylemodel/
SRC_DIR = ROOT / 'src'
TEX_DIR = ROOT / 'textures'
REF_DIR = ROOT / 'reference'
BUILD_DIR = ROOT / 'build'                          # throwaway build outputs
CALIB_DIR = ROOT / 'calibration'                    # rebuild INPUTS from the browser calibration (tools/calibrate.py)
SKIN_CORRECTION = CALIB_DIR / 'skin_correction.npz'
MATERIAL_GAINS = CALIB_DIR / 'material_gains.json'
PREVIEW_DIR = ROOT / 'previews'
PHOTO = REF_DIR / 'kyle-reference.png'
LANDMARKS = REF_DIR / 'landmarks.json'
MASK_DIR = REF_DIR / 'masks'
BLENDER = '/Volumes/Blender/Blender.app/Contents/MacOS/Blender'
BLENDER_PY = '/Volumes/Blender/Blender.app/Contents/Resources/5.3/python/bin/python3.13'
ENV_GLB_REL = '../sunset-environment/sunset-environment.glb'   # loaded by the viewer, never modified

# ----------------------------------------------------------------------------- names
OBJ_HEAD = 'KM_Head'            # skin: face, scalp, ears, neck (one mesh, shape keys)
OBJ_EYE_L = 'KM_Eye_L'          # eyeball incl. iris/cornea (+X, Kyle's left)
OBJ_EYE_R = 'KM_Eye_R'
OBJ_LASHES = 'KM_Lashes'        # optional lash cards (share the blink shape keys)
OBJ_HAIR = 'KM_Hair'            # alpha-tested hair cards
OBJ_HAIR_CAP = 'KM_HairCap'     # opaque dark hair volume under the cards
OBJ_HAIR_SHELL = 'KM_HairShell'  # photo-projected hair volume (hair_shell.py): carries the photo's hair
OBJ_HOODIE = 'KM_Hoodie'        # body, hood, sleeves (fabric)
OBJ_TEE = 'KM_Tee'              # black crew-neck tee seen in the hood opening
OBJ_CORDS = 'KM_Cords'          # braided drawstrings
OBJ_METAL = 'KM_Metal'          # grommets + aglets
OBJ_RIG = 'KM_Rig'              # armature

BONE_ROOT = 'root'
BONE_SPINE = 'spine'
BONE_CHEST = 'chest'
BONE_NECK = 'neck'
BONE_HEAD = 'head'
BONE_EYE_L = 'eye.L'
BONE_EYE_R = 'eye.R'
BONE_SHOULDER_L = 'shoulder.L'
BONE_SHOULDER_R = 'shoulder.R'
BONE_UPPERARM_L = 'upper_arm.L'
BONE_UPPERARM_R = 'upper_arm.R'
BONE_JAW = 'jaw'

MORPH_BLINK_L = 'blink_L'       # Kyle's left eye (+X) closes fully at 1.0
MORPH_BLINK_R = 'blink_R'

MAT_SKIN = 'Skin'
MAT_EYE = 'Eye'
MAT_HAIR = 'Hair'
MAT_HAIR_CAP = 'Hair cap'
MAT_HAIR_SHELL = 'Hair shell'
MAT_LASH = 'Lashes'
MAT_HOODIE = 'Hoodie fleece'
MAT_TEE = 'Tee'
MAT_CORD = 'Drawstring'
MAT_METAL = 'Metal'

# ----------------------------------------------------------------------------- camera + placement
IMG_W, IMG_H = 1086, 1448
CAM_LENS_MM = 65.0
CAM_SENSOR_MM = 36.0
CAM_F_PX = CAM_LENS_MM / CAM_SENSOR_MM * IMG_H        # 2614.2 (sensor fitted to the height)
CAM_CX, CAM_CY = IMG_W / 2.0, IMG_H / 2.0
CAM_PITCH_DEG = 0.8
CAM_WORLD = np.array([0.0, 0.0, 1.62])

IPD_M = 0.062   # assumed pupil distance while converged on the lens (~62.5 mm at infinity)

# The character's root (ground under the plumb line through ear/shoulder) in the world.
# x: under the hoodie's centre; y: 85-90 mm behind the corneal plane (solved below).
CHAR_ORIGIN_WORLD = np.array([0.010, 1.400, 0.0])

# Subject exposure (see setup_subject_world): irradiance/pi of the environment's sky light on a
# camera-facing normal is E_FRONT; the character is lit by the environment light x SUBJECT_GAIN.
# Albedos calibrated under the plain environment light convert with albedo * E_FRONT.
ENV_E_FRONT = (0.247, 0.207, 0.261)
SUBJECT_GAIN = tuple(1.0 / e for e in ENV_E_FRONT)
# The environment's calibrated light balance on its sky light (sky_light_equirect x this = the
# environment's IBL). The single source for the delighting (face_texture.env_radiance), the GLB
# extras and the preview worlds; web/character.js keeps a fallback copy (LIGHT_FALLBACK).
ENV_LIGHT_GAIN = (1.20, 2.14, 1.30)
GROUND_SRGB = (0.30, 0.23, 0.18)    # straw lot (the environment's web IBL ground colour)
# The clothing's vertex AO (Cycles AO baked into the hoodie/tee COLOR_0): (samples, distance m, strength).
# build_character bakes it; hoodie.py estimates the same AO before the bake (its photo shading divides by it).
VERTEX_AO = (64, 0.10, 0.65)
# hoodie.py leaves the fleece's per-vertex chroma tint (RGB multiplier of the diffuse colour) in this point colour
# attribute; bake_vertex_ao folds it into the AO colour (COLOR_0) and removes it.
FLEECE_TINT_ATTR = 'km_tint'

# ----------------------------------------------------------------------------- degraded steps
# A module that falls back instead of doing its job (a name it reads from another module is gone,
# an optional step failed) must not ship silently: it calls degraded(step, msg[, exc]).
# build_character sets STRICT = True (unless --allow-degraded), so the fallback raises and the build
# fails before anything is shipped; the list is recorded in the build log and the GLB extras.
# KM_STRICT=1 in the environment turns it on for any run (e.g. a module test build).
STRICT = os.environ.get('KM_STRICT', '') == '1'
DEGRADED: list = []


class DegradedError(RuntimeError):
    """A module fell back to a degraded result while STRICT is set."""


def degraded(step: str, msg: str, exc: BaseException | None = None) -> None:
    """Record a fallback ('[step] !! degraded: msg'); raise DegradedError when STRICT."""
    text = f'{step}: {msg}' + (f' ({type(exc).__name__}: {exc})' if exc is not None else '')
    DEGRADED.append(text)
    print(f'[{step}] !! degraded: {msg}' + (f' ({type(exc).__name__}: {exc})' if exc is not None else ''))
    if STRICT:
        raise DegradedError(text) from exc

# Eye model (metres)
EYEBALL_RADIUS = 0.0120          # sclera sphere
CORNEA_APEX_FROM_CENTER = 0.0130  # rotation centre -> corneal apex
IRIS_RADIUS = 0.0063              # visible iris: the photo's limbus measures 12.5-12.6 px (HVID ~12.6 mm)


def _cam_rot():
    """World-from-camera rotation (Blender camera: looks -Z_cam, +Y_cam up)."""
    t = math.radians(90.0 + CAM_PITCH_DEG)
    c, s = math.cos(t), math.sin(t)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)


CAM_ROT = _cam_rot()
CAM_CHAR = CAM_WORLD - CHAR_ORIGIN_WORLD             # camera position in the character frame
CAM_FORWARD = CAM_ROT @ np.array([0.0, 0.0, -1.0])    # optical axis (world == char directions)


def world_to_char(p):
    return np.asarray(p, np.float64) - CHAR_ORIGIN_WORLD


def char_to_world(p):
    return np.asarray(p, np.float64) + CHAR_ORIGIN_WORLD


def project(points_char):
    """Character-frame points (N, 3) -> photo pixels (N, 2) and depth along the optical axis (N,)."""
    p = np.atleast_2d(np.asarray(points_char, np.float64)) - CAM_CHAR
    local = p @ CAM_ROT            # = (CAM_ROT^T p^T)^T : camera-local coordinates
    z = -local[:, 2]
    u = CAM_CX + CAM_F_PX * local[:, 0] / z
    v = CAM_CY - CAM_F_PX * local[:, 1] / z
    return np.stack([u, v], -1), z


def pixel_ray(uv):
    """Photo pixels (N, 2) -> unit ray directions (N, 3) in the character/world frame."""
    uv = np.atleast_2d(np.asarray(uv, np.float64))
    local = np.stack([(uv[:, 0] - CAM_CX) / CAM_F_PX, -(uv[:, 1] - CAM_CY) / CAM_F_PX, -np.ones(len(uv))], -1)
    d = local @ CAM_ROT.T
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def backproject(uv, depth):
    """Pixels (N, 2) at optical-axis depth (N,) [m] -> character-frame points (N, 3)."""
    uv = np.atleast_2d(np.asarray(uv, np.float64))
    depth = np.broadcast_to(np.asarray(depth, np.float64), (len(uv),))
    local = np.stack([(uv[:, 0] - CAM_CX) / CAM_F_PX, -(uv[:, 1] - CAM_CY) / CAM_F_PX, -np.ones(len(uv))], -1)
    local = local * depth[:, None]
    return local @ CAM_ROT.T + CAM_CHAR


# ----------------------------------------------------------------------------- landmarks + spec
def landmarks() -> dict:
    return json.loads(LANDMARKS.read_text())


def _solve_eye_depth(L):
    """Optical-axis depth of the corneal plane such that the pupils are IPD_M apart."""
    a, b = np.array(L['eye_R']['iris_center']), np.array(L['eye_L']['iris_center'])
    lo, hi = 0.5, 3.0
    for _ in range(60):
        m = 0.5 * (lo + hi)
        pa, pb = backproject([a, b], [m, m])
        if np.linalg.norm(pa - pb) < IPD_M:
            lo = m
        else:
            hi = m
    return 0.5 * (lo + hi)


def spec() -> dict:
    """Derived metric spec (character frame). Cheap; recomputed on import by callers."""
    L = landmarks()
    d = _solve_eye_depth(L)
    out = {'eye_depth': d, 'mm_per_px_at_eyes': d / CAM_F_PX * 1000.0}
    for side in ('L', 'R'):
        e = L[f'eye_{side}']
        apex = backproject([e['iris_center']], [d])[0]
        ray = apex - CAM_CHAR
        ray /= np.linalg.norm(ray)
        center = apex + ray * CORNEA_APEX_FROM_CENTER     # looking straight into the lens
        out[f'cornea_apex_{side}'] = apex
        out[f'eye_center_{side}'] = center
        out[f'gaze_{side}'] = -ray
    out['eye_mid'] = 0.5 * (out['cornea_apex_L'] + out['cornea_apex_R'])
    return out


# Provisional cranium (scalp surface without hair), shared by head.py and hair.py.
# Ellipsoid in the character frame relative to the corneal-apex midpoint: centred 86 mm
# behind it (+Y) and 20 mm above it, semi-axes x 78 (half breadth incl. scalp),
# y 96 (half length), z 80 mm (vertex ~100 mm above the eye line; the photo's dense
# hair top is ~112 mm above the eyes, so the hair stands ~12 mm on top).
# head.py must keep its scalp within +-2 mm of this above the hairline; hair.py grows
# from it.
CRANIUM_OFFSET = np.array([0.0, 0.086, 0.020])
CRANIUM_AXES = np.array([0.078, 0.096, 0.080])


def cranium(spec_dict=None):
    s = spec_dict or spec()
    return s['eye_mid'] + CRANIUM_OFFSET, CRANIUM_AXES.copy()


# Neck as two horizontal ellipses (centre offset from the corneal-apex midpoint, semi-axes x/y).
# Fitted to the photo's neck outline (about 132 mm wide) and a usual side profile (throat
# ~50 mm behind the corneal plane at the base). head.py builds the neck through them (+-3 mm);
# hoodie.py wraps the tee collar and hood opening around NECK_BASE.
# (Round 13 sets the throat ~28 mm further back under the jaw, head_shape.HeadParams.neck_front_recede, without
# moving these: the hood and tee clear max(nominal, actual neck), and the collar's height keeps its neck.)
NECK_TOP = {'offset': np.array([0.001, 0.082, -0.125]), 'axes': np.array([0.064, 0.055])}   # under the jaw
NECK_BASE = {'offset': np.array([-0.002, 0.100, -0.193]), 'axes': np.array([0.066, 0.058])}  # tee neckline

# Lowest point any viewer framing may show (char frame Z, metres). Everything above is modelled.
VISIBLE_MIN_Z = 1.10


def neck_ellipses(spec_dict=None):
    s = spec_dict or spec()
    top = (s['eye_mid'] + NECK_TOP['offset'], NECK_TOP['axes'].copy())
    base = (s['eye_mid'] + NECK_BASE['offset'], NECK_BASE['axes'].copy())
    return top, base


def skeleton(spec_dict=None):
    """Armature joints in the character frame: {bone: (head, tail, parent)}.

    Deform bones only; the rig is built from this table by build_character.py, and the
    modules weight their meshes to these names (vertex groups)."""
    s = spec_dict or spec()
    em = s['eye_mid']
    x0 = 0.0
    neck_base = em + NECK_BASE['offset']
    skull = em + np.array([0.0, 0.085, -0.062])          # atlas joint, just below/behind the ear canal
    sk = {
        BONE_ROOT: (np.array([x0, 0.0, 0.0]), np.array([x0, 0.0, 0.25]), None),
        BONE_SPINE: (np.array([x0, 0.030, 1.00]), np.array([x0, 0.030, 1.30]), BONE_ROOT),
        BONE_CHEST: (np.array([x0, 0.030, 1.30]), neck_base.copy(), BONE_SPINE),
        BONE_NECK: (neck_base.copy(), skull.copy(), BONE_CHEST),
        BONE_HEAD: (skull.copy(), skull + np.array([0.0, 0.0, 0.17]), BONE_NECK),
        BONE_JAW: (em + np.array([0.0, 0.070, -0.050]), em + np.array([0.0, -0.010, -0.110]), BONE_HEAD),
    }
    for side, sgn in (('L', 1.0), ('R', -1.0)):
        c = s[f'eye_center_{side}']
        sk[BONE_EYE_L if side == 'L' else BONE_EYE_R] = (c.copy(), c + s[f'gaze_{side}'] * 0.02, BONE_HEAD)
        sh = np.array([x0 + sgn * 0.025, 0.010, 1.452])
        ac = np.array([x0 + sgn * 0.170, 0.020, 1.448])
        el = np.array([x0 + sgn * 0.205, 0.045, 1.150])
        sk[BONE_SHOULDER_L if side == 'L' else BONE_SHOULDER_R] = (sh, ac, BONE_CHEST)
        sk[BONE_UPPERARM_L if side == 'L' else BONE_UPPERARM_R] = (ac.copy(), el, BONE_SHOULDER_L if side == 'L' else BONE_SHOULDER_R)
    return sk


# ----------------------------------------------------------------------------- images
def tex_path(name: str) -> Path:
    TEX_DIR.mkdir(parents=True, exist_ok=True)
    return TEX_DIR / name


def save_png(path, array, bits=8):
    """Write float 0..1 (H, W[, C]) to PNG (row 0 = top). Atomic rename.

    RGBA is straight (unassociated) alpha, as PNG, glTF and the browser define it. OpenImageIO's default
    takes the array as associated alpha and divides the colour by alpha on write (a texel of colour 0.2 at
    alpha 0.1 came out white): the attribute below turns that off. read_image does the same on read."""
    arr = np.asarray(array, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    h, w, c = arr.shape
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.stem}.{os.getpid()}.tmp.png')
    out = oiio.ImageOutput.create(str(tmp))
    if bits == 16:
        spec_ = oiio.ImageSpec(w, h, c, oiio.UINT16)
        data = (np.clip(arr, 0.0, 1.0) * 65535.0 + 0.5).astype(np.uint16)
    else:
        spec_ = oiio.ImageSpec(w, h, c, oiio.UINT8)
        data = (np.clip(arr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    spec_.attribute('oiio:UnassociatedAlpha', 1)
    out.open(str(tmp), spec_)
    out.write_image(np.ascontiguousarray(data))
    out.close()
    os.replace(tmp, path)
    return path


def save_image(name: str, array, bits=8) -> Path:
    """Save into textures/ (see save_png)."""
    return save_png(tex_path(name), array, bits)


def read_image(path) -> np.ndarray:
    """Any image -> float32 (H, W, C), row 0 = top, values as stored (sRGB stays sRGB; RGBA keeps
    straight alpha: OpenImageIO would otherwise multiply the colour by alpha on read)."""
    cfg = oiio.ImageSpec()
    cfg.attribute('oiio:UnassociatedAlpha', 1)
    buf = oiio.ImageBuf(str(path), 0, 0, cfg)
    return np.asarray(buf.get_pixels(oiio.FLOAT), dtype=np.float32)


def photo() -> np.ndarray:
    return read_image(PHOTO)[..., :3]


def read_mask(name: str) -> np.ndarray:
    m = read_image(MASK_DIR / f'{name}.png')
    return m[..., 0] if m.ndim == 3 else m


def srgb_to_linear(c):
    c = np.asarray(c, dtype=np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    c = np.clip(np.asarray(c, dtype=np.float64), 0, None)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def sample_bilinear(img, uv):
    """img (H, W, C) float, uv (N, 2) pixel coords (x right, y down; pixel centres at +0.5)."""
    h, w = img.shape[:2]
    x = np.clip(np.asarray(uv[:, 0]) - 0.5, 0, w - 1.001)
    y = np.clip(np.asarray(uv[:, 1]) - 0.5, 0, h - 1.001)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    im = img if img.ndim == 3 else img[..., None]
    a = im[y0, x0] * (1 - fx) + im[y0, x0 + 1] * fx
    b = im[y0 + 1, x0] * (1 - fx) + im[y0 + 1, x0 + 1] * fx
    out = a * (1 - fy) + b * fy
    return out if img.ndim == 3 else out[:, 0]


def gaussian_blur(img, sigma):
    """Separable Gaussian blur (edge-clamped), any (H, W[, C]) float array."""
    if sigma <= 0:
        return np.asarray(img, np.float64)
    r = max(1, int(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    a = np.asarray(img, np.float64)
    pad = [(r, r), (0, 0)] + [(0, 0)] * (a.ndim - 2)
    t = np.pad(a, pad, mode='edge')
    a = sum(k[i] * t[i:i + a.shape[0]] for i in range(2 * r + 1))
    pad = [(0, 0), (r, r)] + [(0, 0)] * (a.ndim - 2)
    t = np.pad(a, pad, mode='edge')
    return sum(k[i] * t[:, i:i + a.shape[1]] for i in range(2 * r + 1))


def smoothstep(e0, e1, x):
    t = np.clip((np.asarray(x, np.float64) - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def value_noise(shape, freq, seed=0, octaves=4, persistence=0.5):
    """Smooth fractal value noise in 0..1 (not tiling)."""
    rng = np.random.default_rng(seed)
    h, w = shape
    out = np.zeros(shape)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        f = freq * 2 ** o
        gy, gx = max(2, int(f * h / max(h, w)) + 2), max(2, int(f * w / max(h, w)) + 2)
        g = rng.random((gy, gx))
        yy = np.linspace(0, gy - 1.001, h)
        xx = np.linspace(0, gx - 1.001, w)
        y0, x0 = np.floor(yy).astype(int), np.floor(xx).astype(int)
        ty, tx = yy - y0, xx - x0
        ty, tx = ty * ty * (3 - 2 * ty), tx * tx * (3 - 2 * tx)
        a = g[y0][:, x0] * (1 - tx) + g[y0][:, x0 + 1] * tx
        b = g[y0 + 1][:, x0] * (1 - tx) + g[y0 + 1][:, x0 + 1] * tx
        out += amp * (a * (1 - ty[:, None]) + b * ty[:, None])
        tot += amp
        amp *= persistence
    return out / tot


def height_to_normal(height, strength=1.0):
    """Tangent-space normal map (0..1 encoded, OpenGL +Y) from a height field."""
    h = np.asarray(height, np.float64)
    gx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * 0.5 * strength
    gy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * 0.5 * strength
    n = np.dstack([-gx, gy, np.ones_like(h)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    return n * 0.5 + 0.5


# ----------------------------------------------------------------------------- Blender helpers
if HAVE_BPY:
    import bpy

    def reset_scene() -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        color_management()

    def color_management(scene=None) -> None:
        """Plain sRGB ('Standard') = three.js NoToneMapping + SRGBColorSpace (same lock as the environment)."""
        scene = scene or bpy.context.scene
        scene.view_settings.view_transform = 'Standard'
        scene.view_settings.look = 'None'
        scene.view_settings.exposure = 0.0
        scene.view_settings.gamma = 1.0
        scene.display_settings.display_device = 'sRGB'

    def collection(name: str, parent=None):
        col = bpy.data.collections.get(name)
        if col is None:
            col = bpy.data.collections.new(name)
            (parent or bpy.context.scene.collection).children.link(col)
        return col

    def load_image(name_or_path, colorspace: str = 'sRGB'):
        path = Path(name_or_path)
        if not path.is_absolute():
            path = tex_path(str(name_or_path))
        for img in bpy.data.images:
            if img.filepath and Path(bpy.path.abspath(img.filepath)).resolve() == path.resolve():
                img.reload()
                img.colorspace_settings.name = colorspace
                return img
        img = bpy.data.images.load(str(path))
        img.name = path.name
        img.colorspace_settings.name = colorspace
        return img

    def mesh_from_arrays(name: str, verts, faces, *, uvs=None, material_indices=None,
                         materials=(), smooth=True):
        """verts (N, 3); faces list of index tuples; uvs (L, 2) per face corner in face order
        (or {name: (L, 2)}); material_indices per face into ``materials``."""
        verts = np.asarray(verts, dtype=np.float32)
        me = bpy.data.meshes.new(name)
        me.vertices.add(len(verts))
        me.vertices.foreach_set('co', verts.ravel())
        sizes = np.array([len(f) for f in faces], dtype=np.int32)
        starts = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int32)
        flat = np.fromiter((i for f in faces for i in f), dtype=np.int32, count=int(sizes.sum()))
        me.loops.add(len(flat))
        me.loops.foreach_set('vertex_index', flat)
        me.polygons.add(len(faces))
        me.polygons.foreach_set('loop_start', starts)
        me.polygons.foreach_set('loop_total', sizes)
        if uvs is not None:
            maps = uvs if isinstance(uvs, dict) else {'UVMap': uvs}
            for uv_name, arr in maps.items():
                layer = me.uv_layers.new(name=uv_name)
                layer.data.foreach_set('uv', np.asarray(arr, dtype=np.float32).ravel())
        for m in materials:
            me.materials.append(m)
        if material_indices is not None:
            me.polygons.foreach_set('material_index', np.asarray(material_indices, dtype=np.int32))
        me.update(calc_edges=True)
        me.validate(clean_customdata=False)
        me.polygons.foreach_set('use_smooth', np.full(len(faces), bool(smooth)))
        return me

    def object_from_mesh(name: str, me, col=None):
        obj = bpy.data.objects.new(name, me)
        (col or bpy.context.scene.collection).objects.link(obj)
        return obj

    def pbr_material(name: str, *, base_color=(0.5, 0.5, 0.5), base_color_tex=None,
                     vertex_color=None, alpha_clip=False, normal_tex=None, normal_strength=1.0,
                     roughness=0.8, metallic=0.0, specular_level=0.5, double_sided=False,
                     uv_map=None, subsurface=0.0, subsurface_radius=(1.0, 0.35, 0.2),
                     subsurface_scale=0.003, coat=0.0, coat_roughness=0.05,
                     roughness_tex=None):
        """glTF-exportable Principled material. base_color is linear RGB (used without a texture).
        ``alpha_clip``: texture alpha -> ROUND -> Alpha (glTF MASK, cut-off 0.5).
        Subsurface/coat only affect Cycles previews (glTF ignores SSS; coat -> KHR_materials_clearcoat)."""
        mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new('ShaderNodeOutputMaterial'); out.location = (500, 0)
        bsdf = nt.nodes.new('ShaderNodeBsdfPrincipled'); bsdf.location = (200, 0)
        nt.links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])
        bsdf.inputs['Roughness'].default_value = roughness
        bsdf.inputs['Metallic'].default_value = metallic
        bsdf.inputs['Specular IOR Level'].default_value = specular_level
        if subsurface > 0:
            bsdf.inputs['Subsurface Weight'].default_value = subsurface
            bsdf.inputs['Subsurface Radius'].default_value = subsurface_radius
            bsdf.inputs['Subsurface Scale'].default_value = subsurface_scale
        if coat > 0:
            bsdf.inputs['Coat Weight'].default_value = coat
            bsdf.inputs['Coat Roughness'].default_value = coat_roughness
        uv = None
        if uv_map:
            uv = nt.nodes.new('ShaderNodeUVMap'); uv.uv_map = uv_map; uv.location = (-900, 0)
        color_socket = None
        if base_color_tex:
            tex = nt.nodes.new('ShaderNodeTexImage'); tex.location = (-600, 150)
            tex.image = load_image(base_color_tex, 'sRGB')
            tex.interpolation = 'Linear'
            if uv:
                nt.links.new(uv.outputs['UV'], tex.inputs['Vector'])
            color_socket = tex.outputs['Color']
            if alpha_clip:
                rnd = nt.nodes.new('ShaderNodeMath'); rnd.operation = 'ROUND'; rnd.location = (-150, -150)
                nt.links.new(tex.outputs['Alpha'], rnd.inputs[0])
                nt.links.new(rnd.outputs[0], bsdf.inputs['Alpha'])
        else:
            bsdf.inputs['Base Color'].default_value = (*base_color, 1.0)
        if vertex_color:
            vc = nt.nodes.new('ShaderNodeVertexColor'); vc.layer_name = vertex_color; vc.location = (-600, -100)
            mix = nt.nodes.new('ShaderNodeMix'); mix.location = (-250, 100)
            mix.data_type = 'RGBA'; mix.blend_type = 'MULTIPLY'
            mix.inputs['Factor'].default_value = 1.0
            if color_socket is None:
                mix.inputs['A'].default_value = (*base_color, 1.0)
            else:
                nt.links.new(color_socket, mix.inputs['A'])
            nt.links.new(vc.outputs['Color'], mix.inputs['B'])
            color_socket = mix.outputs['Result']
        if color_socket is not None:
            nt.links.new(color_socket, bsdf.inputs['Base Color'])
        if roughness_tex:
            rt = nt.nodes.new('ShaderNodeTexImage'); rt.location = (-600, -150)
            rt.image = load_image(roughness_tex, 'Non-Color')
            if uv:
                nt.links.new(uv.outputs['UV'], rt.inputs['Vector'])
            sep = nt.nodes.new('ShaderNodeSeparateColor'); sep.location = (-300, -150)
            nt.links.new(rt.outputs['Color'], sep.inputs['Color'])
            nt.links.new(sep.outputs['Green'], bsdf.inputs['Roughness'])   # glTF ORM: G = roughness
        if normal_tex:
            ntex = nt.nodes.new('ShaderNodeTexImage'); ntex.location = (-600, -350)
            ntex.image = load_image(normal_tex, 'Non-Color')
            if uv:
                nt.links.new(uv.outputs['UV'], ntex.inputs['Vector'])
            nmap = nt.nodes.new('ShaderNodeNormalMap'); nmap.location = (-250, -350)
            nmap.inputs['Strength'].default_value = normal_strength
            if uv_map:
                nmap.uv_map = uv_map
            nt.links.new(ntex.outputs['Color'], nmap.inputs['Color'])
            nt.links.new(nmap.outputs['Normal'], bsdf.inputs['Normal'])
        mat.use_backface_culling = not double_sided
        mat.surface_render_method = 'DITHERED'
        return mat

    def enable_gpu() -> str:
        prefs = bpy.context.preferences.addons['cycles'].preferences
        try:
            prefs.compute_device_type = 'METAL'
            prefs.get_devices()
            for d in prefs.devices:
                d.use = d.type == 'METAL'
            bpy.context.scene.cycles.device = 'GPU'
            return 'GPU'
        except Exception:
            bpy.context.scene.cycles.device = 'CPU'
            return 'CPU'

    # Sky light of the sunset environment (snapshot textures/env_sky_light_equirect.png, its
    # earth shadow + zenith lift baked in) times the environment's calibrated light balance
    # (ENV_LIGHT_GAIN and GROUND_SRGB are defined at module level, above).

    def setup_subject_world(ground=True):
        """The CHARACTER's light: the environment's sky light (same directions and colours)
        scaled per channel so a camera-facing surface gets irradiance 1 ('subject exposure').
        The phone exposed Kyle about 4x brighter (and warmer) than the dim sky behind the
        camera can physically light him; with this light, albedo = the photo's front-facing
        colour. All character albedos are calibrated under it; web/main.js lights the character
        with the same gain (SUBJECT_GAIN x the environment IBL)."""
        w = setup_preview_world(1.0, ground)
        mix = next(n for n in w.node_tree.nodes if n.type == 'MIX')
        mix.inputs[7].default_value = (*[ENV_LIGHT_GAIN[i] * SUBJECT_GAIN[i] for i in range(3)], 1.0)
        return w

    def setup_preview_world(strength=1.0, ground=True):
        """World = the environment's sky light; optional straw ground disc for the bounce."""
        world = bpy.data.worlds.get('KM sunset light') or bpy.data.worlds.new('KM sunset light')
        world.use_nodes = True
        nt = world.node_tree
        nt.nodes.clear()
        out = nt.nodes.new('ShaderNodeOutputWorld'); out.location = (400, 0)
        bg = nt.nodes.new('ShaderNodeBackground'); bg.location = (200, 0)
        env = nt.nodes.new('ShaderNodeTexEnvironment'); env.location = (-300, 0)
        env.image = load_image('env_sky_light_equirect.png', 'sRGB')
        mix = nt.nodes.new('ShaderNodeMix'); mix.location = (0, 0)
        mix.data_type = 'RGBA'; mix.blend_type = 'MULTIPLY'
        mix.inputs['Factor'].default_value = 1.0
        nt.links.new(env.outputs['Color'], mix.inputs[6])
        mix.inputs[7].default_value = (*ENV_LIGHT_GAIN, 1.0)
        nt.links.new(mix.outputs[2], bg.inputs['Color'])
        bg.inputs['Strength'].default_value = strength
        nt.links.new(bg.outputs['Background'], out.inputs['Surface'])
        bpy.context.scene.world = world
        if ground and bpy.data.objects.get('KM preview ground') is None:
            me = bpy.data.meshes.new('KM preview ground')
            n = 64
            ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
            verts = [(0.0, 0.0, 0.0)] + [(40 * math.cos(a), 40 * math.sin(a), 0.0) for a in ang]
            faces = [(0, 1 + i, 1 + (i + 1) % n) for i in range(n)]
            me.from_pydata(verts, [], faces)
            ob = bpy.data.objects.new('KM preview ground', me)
            bpy.context.scene.collection.objects.link(ob)
            g = srgb_to_linear(np.array(GROUND_SRGB))
            ob.data.materials.append(pbr_material('KM preview ground', base_color=tuple(g), roughness=1.0,
                                                  specular_level=0.2))
            ob.visible_camera = False     # lights the character, never seen (renders composite on the photo)
        return world

    def photo_camera(name='KM photo camera'):
        """The photo camera in the character frame (renders at 1086x1448 line up with the photo)."""
        scene = bpy.context.scene
        cd = bpy.data.cameras.get(name) or bpy.data.cameras.new(name)
        cd.lens = CAM_LENS_MM
        cd.sensor_width = CAM_SENSOR_MM
        cd.sensor_fit = 'VERTICAL'
        cd.sensor_height = CAM_SENSOR_MM
        cd.clip_start = 0.05
        cd.clip_end = 200.0
        ob = bpy.data.objects.get(name) or bpy.data.objects.new(name, cd)
        if ob.name not in scene.collection.objects and not ob.users_collection:
            scene.collection.objects.link(ob)
        ob.location = tuple(CAM_CHAR)
        ob.rotation_euler = (math.radians(90.0 + CAM_PITCH_DEG), 0.0, 0.0)
        scene.render.resolution_x, scene.render.resolution_y = IMG_W, IMG_H
        scene.render.resolution_percentage = 100
        return ob

    def look_camera(name, location, target, lens=65.0, sensor=36.0):
        from mathutils import Vector
        cd = bpy.data.cameras.get(name) or bpy.data.cameras.new(name)
        cd.lens = lens; cd.sensor_width = sensor; cd.clip_start = 0.02; cd.clip_end = 200.0
        ob = bpy.data.objects.get(name) or bpy.data.objects.new(name, cd)
        if not ob.users_collection:
            bpy.context.scene.collection.objects.link(ob)
        ob.location = tuple(location)
        ob.rotation_euler = (Vector(target) - Vector(location)).to_track_quat('-Z', 'Y').to_euler()
        return ob

    def cycles_settings(samples=64, transparent=True):
        scene = bpy.context.scene
        scene.render.engine = 'CYCLES'
        enable_gpu()
        cy = scene.cycles
        cy.samples = samples
        cy.use_adaptive_sampling = True
        cy.adaptive_threshold = 0.03
        cy.use_denoising = True
        cy.max_bounces = 8
        cy.transparent_max_bounces = 64
        scene.render.film_transparent = transparent
        scene.render.image_settings.file_format = 'PNG'
        scene.render.image_settings.color_mode = 'RGBA' if transparent else 'RGB'
        color_management(scene)

    def render_to(path, camera=None, resolution=None):
        scene = bpy.context.scene
        if camera is not None:
            scene.camera = camera
        if resolution:
            scene.render.resolution_x, scene.render.resolution_y = resolution
            scene.render.resolution_percentage = 100
        scene.render.filepath = str(path)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.render.render(write_still=True)
        return path
