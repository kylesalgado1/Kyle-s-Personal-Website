"""Kyle's hair: KM_HairCap (opaque volume shell) + KM_Hair (alpha-tested hair cards).

Everything is procedural (seeded, deterministic) and built from the photo:

* HEAD PROXY. A smooth union of ellipsoids (the shared cranium ``C.cranium()`` plus a lower
  skull, jaw, cheek/TMJ, temple, neck and two ears placed from the landmarks) gives the inner
  radius ``R_in(w)`` along unit directions ``w`` from the hair centre ``O``. It is a
  conservative stand-in for head.py below the hairline (hair must stay outside it); when the
  integrator has already built ``KM_Head`` in the scene, ``build()`` also pushes every hair
  vertex / quad centre >= 1.6 mm outside that real mesh (``push_out_of_head``).
* ENVELOPE. The outer hair surface ``R_out(w)`` is a loft of superellipse cross-sections:
  left/right extents from the photo's ``hair_outline`` (with the ear-level steps replaced by a
  hanging curtain) times the fitted ``FIT_ROWS`` scales (faded out toward the back); front/back
  extents from a side profile (cranium + designed thickness, hair hanging at the back). Over
  the forehead it is pulled down onto the skin so the fringe lies on it; below the ears the
  layers hang straight (``T_HANG``) instead of following the neck.
* STRANDS. Roots are blue-noise samples on the scalp inside a male hairline (~67 mm above the
  eyes, receding temples, sideburns to the ear top, low nape). Each strand rises from the
  scalp to its layer ``h`` (fraction of the local thickness; roots near the hairline stay
  underneath) and follows a flow field: away from a crown whorl (behind the camera's top
  silhouette), gravity, the fringe sweep (``SWEEP_*``: toward photo left, the hair right of the
  part curling toward Kyle's left temple), a push that opens the part (``WEDGE``), and a
  forward sweep at the temples. CLUMPS: ~320 guide strands are grown first and every strand is
  pulled toward the guide nearest its root, more and more along its length (pointed clumps with
  gaps between them); each clump has its own end height and tone, strands near a clump's edge
  end higher. Strands stop where the photo shows skin in front of them (fringe edge =
  bangs_edge with pointed clump tips, visible lower ears), in front of the pinna at the ear top
  (``SIDEBURN_Z``), beside the pinna over its top only (the ears stay clear from the side), and
  at per-layer bottom heights: behind the ear the outer layers step down to where the photo's
  outline steps in and fall further down the back (``OUT_*``), the inner layers reach the nape
  (``IN_*``; then the hood clip). Five photo-traced clumps (``GUIDES``) model the hair right of
  the part. Photo-space tests use the hair as build_character will pose it (``head.R_POSE``).
* SCENE. ``build()`` uses what the integrator has already built: KM_Head (the real pinnae for
  the ear rules, strands whose cards cross it trimmed, every vertex pushed >= 1.6 mm out, the
  neck share of the skinning weights copied from the skin under the hair) and KM_Hoodie
  (strands stop ``HOOD_CLEAR`` before it). Without them it falls back to the proxy ears, a
  fixed ``NAPE_FLOOR`` and a fixed neck blend.
* CARDS. Every strand is a tapered ribbon (5-14 mm; flyaways 1.5-2 mm) lying in the hair surface,
  twisted a little, UV-mapped to a strip of ``textures/hair_basecolor.png`` (RGBA atlas: dense,
  medium, wispy, fine strips of frayed sub-strand clumps; ``hair_normal.png`` from the strand
  relief). Shading normals = the smooth envelope normal (tipped up a little where the hair
  hangs), so the cards shade as one volume. A vertex colour ``HairTone`` (COLOR_0) carries the
  occlusion three.js does not compute (by height and azimuth, deeper layers darker) and the
  per-clump tone variation. Strands stopped by the photo end on the dense part of the strip
  (crisp edges that survive alpha-test + mip-mapping); the others end in frayed tips.
* CAP. An opaque, darker shell under the lowest dense card layer (deeper on top), over the
  scalp and wherever strands are dense (never on the forehead or over the visible ears), so
  gaps between clumps read as shadow, not scalp. It never pokes past the cards' silhouette.
* COLOUR is calibrated on three.js captures of the exported character (see HAIR_ALBEDO).

Run inside Blender (previews + metrics into previews/hair/):
``Blender -b --factory-startup --python hair.py -- [--quick] [--views] [--fit N [--fit-write]]``
standalone (proxy head), or ``Blender -b kylemodel.blend --python hair.py -- --in-scene [...]``
to rebuild the hair inside an assembled scene (real head and hood; never saved). FIT_ROWS was
last fitted with ``--fit 4 --fit-write --in-scene`` on the 17:58 kylemodel.blend.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

SEED = 1127
# The albedo / specular constants below are written in the environment-light convention: the
# integrator converts them to the subject light (build_character.convert_material_to_subject:
# albedo x ENV_E_FRONT, specular level x mean(ENV_E_FRONT)). Their values were fitted on three.js
# captures of the converted, exported character (web gain for Hair / Hair cap = 1.0), not in Cycles.
CALIBRATED_UNDER = 'environment'
TEX_BASE = 'hair_basecolor.png'
TEX_NORMAL = 'hair_normal.png'
ATLAS = 2048
PREVIEW = C.PREVIEW_DIR / 'hair'

# Albedo of the hair texture (linear RGB, environment-light convention: build_character multiplies
# it by ENV_E_FRONT and the specular level by mean(ENV_E_FRONT)) before per-strand variation and
# HairTone. Calibrated against the SHIPPED renderer: three.js captures of the exported character at
# the photo framing (viewer ?capture, web gains for Hair / Hair cap = 1.0), band means over the
# photo's hair region. three.js has no occlusion and lights the hair with the subject light, so the
# Cycles previews of this module (environment light, with occlusion) come out darker by design.
HAIR_ALBEDO = (0.0355, 0.0180, 0.0214)
CAP_ALBEDO_SCALE = 0.32          # cap: same hue, darker (gaps between clumps read as shadow)
HAIR_ROUGHNESS = 0.32
# Specular is kept low: on the near-black albedo a strong sky reflection makes the hair grey-green
# in three.js (the subject light boosts green the most) and it alone exceeded the photo.
HAIR_SPECULAR = 0.05
CAP_SPECULAR = 0.05
# Specular tint (exports as KHR_materials_specular specularColorFactor; three.js applies it to F0):
# starts from ENV_E_FRONT / max (0.946, 0.793, 1.0), which undoes the subject light's green bias in
# the reflections, trimmed on the three.js captures (the top's sheen still read green).
HAIR_SPEC_TINT = (0.95, 0.70, 0.92)
# Vertex-colour tone ('HairTone', multiplies the albedo; exported as COLOR_0): three.js lights every
# card with the unoccluded sky, so the tone carries the occlusion the photo shows, by height and by
# azimuth (front: fringe and top; side: temples, around and below the ears). Fitted per photo band
# on three.js captures. Deeper card layers are darker (self-shadowing inside the volume).
TONE_Z = [1.540, 1.600, 1.640, 1.680, 1.720, 1.750, 1.790]
TONE_FRONT = [0.95, 0.88, 0.75, 1.24, 1.05, 0.68, 0.65]
TONE_SIDE = [0.95, 0.88, 0.71, 1.18, 1.05, 0.68, 0.65]
TONE_SIDE_AZ = (35.0, 60.0)        # |azimuth| (deg) blending TONE_FRONT into TONE_SIDE
LAYER_SHADE = [0.45, 0.64, 0.94, 1.00, 1.00]      # base, mid, outer, top, flyaways
TONE_HEADROOM = 2.2                # texture albedo x this, HairTone / this (tones up to 2.2)
# shading normals tip up where the hair hangs (was 0.45: in three.js, with no occlusion, that lit the
# hair at ear level from the bright upper sky and made it the brightest band)
SHADE_UP_BIAS = 0.10

# Silhouette refinement (image rows v -> scale of the loft's left/right half-widths), fitted with
# the head pose applied: `Blender -b kylemodel.blend --python hair.py -- --fit 4 --fit-write
# --in-scene` rebuilds the hair in the assembled scene (real KM_Head + KM_Hoodie, as holdouts;
# without --in-scene: a fresh scene with the proxy head) and renders it through the photo camera,
# compares each row's outer extents (alpha > 0.5, thin flyaways ignored) with masks/hair.png,
# scales the row by the ratio of the distances from the head centre (damped, smoothed over ~8 px)
# and rewrites this block. Refit after changing the envelope, the flow, the strand rules,
# head.R_POSE or the head's ears.
# FIT_ROWS_BEGIN
FIT_ROWS = [  # (v_px, scale_left, scale_right)
    (440, 0.7746, 0.5835),
    (462, 0.7746, 0.5835),
    (470, 0.7798, 0.6035),
    (478, 0.7875, 0.6562),
    (486, 0.7914, 0.7265),
    (494, 0.8044, 0.7875),
    (502, 0.8404, 0.8263),
    (510, 0.8929, 0.8550),
    (518, 0.9302, 0.8840),
    (526, 0.9410, 0.9035),
    (534, 0.9415, 0.9142),
    (542, 0.9505, 0.9401),
    (550, 0.9671, 0.9760),
    (558, 0.9765, 0.9901),
    (566, 0.9792, 0.9865),
    (574, 0.9903, 0.9912),
    (582, 1.0078, 1.0095),
    (590, 1.0181, 1.0237),
    (598, 1.0193, 1.0251),
    (606, 1.0133, 1.0243),
    (614, 1.0053, 1.0309),
    (622, 0.9988, 1.0438),
    (630, 0.9916, 1.0529),
    (638, 0.9837, 1.0546),
    (646, 0.9809, 1.0554),
    (654, 0.9877, 1.0562),
    (662, 0.9993, 1.0541),
    (670, 1.0062, 1.0521),
    (678, 1.0059, 1.0545),
    (686, 1.0017, 1.0606),
    (694, 0.9972, 1.0683),
    (702, 0.9934, 1.0720),
    (710, 0.9917, 1.0669),
    (718, 0.9931, 1.0613),
    (726, 0.9949, 1.0672),
    (734, 0.9944, 1.0732),
    (742, 0.9917, 1.0506),
    (750, 0.9886, 0.9878),
    (758, 0.9923, 0.9043),
    (766, 1.0071, 0.8390),
    (774, 1.0273, 0.8130),
    (782, 1.0463, 0.8208),
    (790, 1.0500, 0.8497),
    (798, 1.0208, 0.8868),
    (806, 0.9617, 0.9282),
    (814, 0.8924, 0.9807),
    (822, 0.8285, 1.0278),
    (830, 0.7809, 1.0439),
    (838, 0.7593, 1.0316),
    (846, 0.7812, 1.0092),
    (854, 0.8768, 1.0019),
    (862, 1.0567, 1.0279),
    (870, 1.2632, 1.0876),
    (878, 1.4094, 1.1662),
    (886, 1.4457, 1.2354),
    (894, 1.4122, 1.2743),
    (960, 1.4122, 1.2743),
]
# FIT_ROWS_END

# Layers: name, h range (fraction of local thickness), card width range (m), strip kind,
# twist (deg), number of strands, Poisson min distance (m), length range (m)
LAYERS = [
    ('base',  (0.46, 0.60), (0.010, 0.014), 'dense',  10.0, 300, 0.0095, (0.080, 0.165)),
    ('mid',   (0.60, 0.74), (0.008, 0.012), 'medium', 16.0, 380, 0.0085, (0.090, 0.175)),
    ('outer', (0.74, 0.88), (0.007, 0.010), 'medium', 22.0, 420, 0.0080, (0.095, 0.180)),
    ('top',   (0.86, 1.00), (0.005, 0.008), 'wispy',  30.0, 400, 0.0085, (0.095, 0.185)),
]
N_FLYAWAY = 12
T_HANG = 0.030          # max hair-layer thickness where the hair hangs free (below the ears)
CLEAR = 0.0030          # inner surface = proxy + CLEAR (>= 1.5 mm off the cranium)
CLEAR_FRINGE = 0.0040   # extra stand-off on the forehead (the real brow may sit proud)
STEP = 0.0025           # strand integration step (m)

# Clumps: the photo's hair is made of distinct pointed clumps with darker gaps. Clump guide strands
# are grown first (blue noise over the scalp); every strand is pulled toward the guide nearest its
# root, more strongly along its length, so the tips converge; each clump ends at its own height
# (ragged, layered ends instead of one cut line) and the strands near a clump's edge end earlier
# (pointed tips). Per clump a tone variation, a little lighter on the clump's crest.
N_CLUMPS = 320
CLUMP_DMIN = 0.0098                     # guide-root spacing (m)
CLUMP_PULL = (0.40, 0.55, 0.70, 0.75)   # tip convergence by layer (base, mid, outer, top)
CLUMP_RAMP = 0.030                      # the pull reaches full strength this far along a strand (m)
CLUMP_LEN = 0.028                       # approach length of the pull (m)
CLUMP_TIP_DZ = 1.3                      # pointed tips: end higher by this x the root offset from the guide
CLUMP_ZOFF_MAX = 0.024                  # per-clump shortening of the ends (m)
CLUMP_ZOFF_LAYER = (0.30, 0.60, 1.00, 1.00)
CLUMP_TONE_SD = 0.30
FRINGE_PULL = 0.8                       # clumping over the forehead, relative (photo-traced edge)
TEMPLE_PULL = 0.5                       # and down the temples (seen at a grazing angle)

# Hood: when KM_Hoodie is in the scene (build_character builds it before the hair), strands stop
# HOOD_CLEAR before its surface (posed positions), so the tips clear the hood at rest and during the
# viewer's look-at head turns (the lowest hair also follows the neck, see _skin_weights).
HOOD_CLEAR = 0.0040
# Without a hood in the scene (standalone previews, --skip hoodie): the lowest the nape/back hair
# may reach (|azimuth| >= 100 deg); about where the clip against the 17:58 hoodie ends it.
NAPE_FLOOR = 1.546


# ============================================================================ context
class _Ctx:
    pass


_CTX = None


def ctx():
    """Derived constants (spec, proxy, hairline, masks). Cached."""
    global _CTX
    if _CTX is not None:
        return _CTX
    k = _Ctx()
    k.S = C.spec()
    k.L = C.landmarks()
    k.em = k.S['eye_mid']
    k.x0 = float(k.em[0])
    k.cr_c, k.cr_a = C.cranium(k.S)
    k.O = np.array([k.x0, 0.005, 1.655])
    k.ells = _proxy_ellipsoids(k)
    k.skin_stack = _skin_stack()
    k.hair_mask = C.read_mask('hair') > 0.5
    # crown whorl well behind the photo camera's top silhouette (the strands diverge there; a whorl
    # near the silhouette cut a notch into the top)
    k.whorl = np.array([k.x0 + 0.010, 0.075, 1.755])
    k.pose_M = head_pose_matrix()
    k.ear_geom = _ear_geom_proxy(k)
    k.hood = None
    _CTX = k
    return k


def _ear_geom_proxy(k):
    """Per side (index 0 = Kyle's right -X, 1 = left +X): the pinna's front/back (y), inner edge
    (|dx| from x0) and top (z) in the canonical hair frame. From the proxy ears (landmarks) unless
    build() finds KM_Head (then _ear_geom_from_head)."""
    g = {'y_front': np.zeros(2), 'y_back': np.zeros(2), 'dx_in': np.zeros(2), 'z_top': np.zeros(2), 'source': 'proxy'}
    for name, c, a, _ in k.ells:
        if name not in ('ear_R', 'ear_L'):
            continue
        i = 0 if name == 'ear_R' else 1
        g['y_front'][i] = c[1] - a[1]
        g['y_back'][i] = c[1] + a[1]
        g['dx_in'][i] = abs(c[0] - k.x0) - a[0]
        g['z_top'][i] = c[2] + a[2]
    return g


# The footprint the hair's ear rules were tuned on (the round-2/3 slab ears' pinna bounds, canonical hair frame, m;
# index 0 = Kyle's right): the ears are closed smooth shells now, 3 mm narrower front-to-back (Kyle's left ear's front,
# his right ear's back). With their own bounds the strand rules beside and in front of the pinna (sideburns, the curtain
# kept clear of the ear) grew other strands near the ears (the cards' coverage of the shell within ~40 mm of them
# changed), and through the shell's fit to the cards' envelope the curtain moved well beyond them (shell radius vs the
# base: p95 1.4 mm even 80 mm from the ears; with this footprint 0.0 mm there, and the cards' coverage is the base's).
# The rules keep clear of this footprint and of the real pinna wherever it reaches beyond it (_ear_geom_from_head).
EAR_FOOTPRINT = {'y_front': (-0.007672456531231178, -0.009595580226769984),
                 'y_back': (0.015263015866385551, 0.012780598078797875),
                 'dx_in': (0.06886567304578535, 0.06956772857971727),
                 'z_top': (1.6592604355616911, 1.6591894412823935)}


def _ear_geom_from_head(k, head):
    """Pinna bounds from KM_Head's ear vertices (custom property km_ear_vertex_ranges), unposed into
    the canonical hair frame, grown to at least EAR_FOOTPRINT. None if the head carries no ear ranges."""
    rng = head.get('km_ear_vertex_ranges')
    if not rng:
        return None
    n = len(head.data.vertices)
    co = np.zeros(n * 3)
    head.data.vertices.foreach_get('co', co)
    co = co.reshape(-1, 3) @ np.asarray(head.matrix_world)[:3, :3].T + np.asarray(head.matrix_world)[:3, 3]
    g = {'y_front': np.zeros(2), 'y_back': np.zeros(2), 'dx_in': np.zeros(2), 'z_top': np.zeros(2), 'source': 'KM_Head'}
    for start, end, side in rng:
        P = unposed(k, co[int(start):int(end)])
        i = 1 if side > 0 else 0
        g['y_front'][i] = P[:, 1].min()
        g['y_back'][i] = P[:, 1].max()
        g['dx_in'][i] = np.abs(P[:, 0] - k.x0).min()
        g['z_top'][i] = P[:, 2].max()
    for key, grow in (('y_front', np.minimum), ('y_back', np.maximum), ('dx_in', np.minimum), ('z_top', np.maximum)):
        g[key] = grow(g[key], np.array(EAR_FOOTPRINT[key]))
    return g


def head_pose_matrix():
    """build_character.py rotates the hair with the head's photo pose (head.R_POSE: small yaw and
    roll about the corneal-apex midpoint) so it rides on the posed scalp. The hair is grown on
    the canonical cranium, but every photo-space rule (and the previews) uses the posed position,
    so the final, posed hair is what matches the photo. Identity if head.py is unavailable."""
    try:
        import head as HD
        Pm = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)     # head frame -> character axes
        M = Pm @ np.asarray(HD.R_POSE, float) @ Pm.T
        head_pose_matrix.applied = (f'head.R_POSE (yaw {getattr(HD, "YAW_DEG", "?")} deg, '
                                    f'roll {getattr(HD, "ROLL_DEG", "?")} deg)')
        return M
    except Exception as e:  # pragma: no cover - head.py missing or broken
        C.degraded('hair', 'head pose unavailable: the photo rules use the unposed frame and the posed hair '
                   'sits a few px off the photo', e)
        head_pose_matrix.applied = None
        return np.eye(3)


def posed(k, P):
    """Canonical hair points -> where they end up after the head pose (character frame)."""
    return k.em + (np.atleast_2d(P) - k.em) @ k.pose_M.T


def unposed(k, P):
    return k.em + (np.atleast_2d(P) - k.em) @ k.pose_M


# ============================================================================ small helpers
def _norm(v):
    v = np.asarray(v, np.float64)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def _ss(e0, e1, x):
    return C.smoothstep(e0, e1, x)


def azel(k, P):
    """Azimuth (deg; 0 = front -Y, +90 = +X Kyle's left) and elevation (deg) around O."""
    d = np.atleast_2d(P) - k.O
    az = np.degrees(np.arctan2(d[:, 0], -d[:, 1]))
    el = np.degrees(np.arctan2(d[:, 2], np.hypot(d[:, 0], d[:, 1])))
    return az, el


def _shift(m, dy, dx):
    H, W = m.shape
    out = np.zeros_like(m)
    ys = slice(max(dy, 0), H + min(dy, 0)); yd = slice(max(-dy, 0), H + min(-dy, 0))
    xs = slice(max(dx, 0), W + min(dx, 0)); xd = slice(max(-dx, 0), W + min(-dx, 0))
    out[ys, xs] = m[yd, xd]
    return out


def _erode(m, n):
    for _ in range(n):
        m = m & _shift(m, 1, 0) & _shift(m, -1, 0) & _shift(m, 0, 1) & _shift(m, 0, -1)
    return m


def _dilate(m, n):
    for _ in range(n):
        m = m | _shift(m, 1, 0) | _shift(m, -1, 0) | _shift(m, 0, 1) | _shift(m, 0, -1)
    return m


def _skin_stack():
    """Skin mask eroded by 0..6 px (strand-tip jitter: wispy ends reach a little over the skin).
    Forehead skin seen *through* the fringe above bangs_edge (the part) does not stop strands:
    the part is opened by the flow instead (see WEDGE), so the hair beside it stays continuous."""
    skin = C.read_mask('skin') > 0.5
    be = np.array(C.landmarks()['bangs_edge']['points'], float)
    xs = np.arange(C.IMG_W) + 0.5
    yb = np.interp(xs, be[:, 0], be[:, 1], left=-1, right=-1)
    Y = np.mgrid[0:C.IMG_H, 0:C.IMG_W][0] + 0.5
    above = (Y < yb[None, :] - 3.0) & (yb[None, :] > 0)
    skin &= ~above
    return [_erode(skin, n) for n in SKIN_ERODE] + [_dilate(skin, n) for n in FRINGE_INNER_STOP]


SKIN_ERODE = (0, 2, 4, 6, 8, 11)    # px; index = how far a strand tip may reach over the skin
# over the forehead the inner layers (base, mid) stop this many px above the skin (two patterns by
# photo x), with frayed tips, so the fringe's very edge is the outer cards' pointed clumps. Kept
# small: in three.js (alpha-test 0.3 on mip-mapped strands) a 5-10 px stop opened the forehead
# 20-30 px above the photo's fringe edge
FRINGE_INNER_STOP = (0, 3)


def _fringe_points(u):
    """Erosion index for fringe tips by photo x: groups of strands end lower, so the fringe
    edge breaks into pointed clumps (period ~30 px) instead of one straight line."""
    ph = u / 31.0
    cell = np.floor(ph)
    jit = np.sin(cell * 12.9898) * 43758.5453
    jit = jit - np.floor(jit)
    tri = 1.0 - np.abs(2.0 * (ph - cell) - 1.0)          # 0 at cell edges, 1 in the middle
    return np.clip(np.round(tri * (1.2 + 2.6 * jit)), 0, len(SKIN_ERODE) - 1).astype(int)


# the part: a narrow sliver of forehead between two left-swept clumps (photo px; masks/hair.png
# shows it 2-6 px wide from (642, 583) to (603, 613)), opened by pushing strands sideways off its
# centre line
WEDGE = ((646.0, 578.0), (602.0, 615.0))
WEDGE_HALF = (1.5, 4.0)         # half-width (px) at the top / bottom end


def _poly_row_extents(poly, v):
    """Outermost x crossings of a closed polygon with the row y = v (NaN where none)."""
    P = np.asarray(poly, float)
    Q = np.roll(P, -1, axis=0)
    v = np.atleast_1d(np.asarray(v, float))
    y0, y1 = P[:, 1][None, :], Q[:, 1][None, :]
    x0, x1 = P[:, 0][None, :], Q[:, 0][None, :]
    vv = v[:, None]
    cross = ((y0 <= vv) & (y1 > vv)) | ((y1 <= vv) & (y0 > vv))
    t = (vv - y0) / np.where(np.abs(y1 - y0) < 1e-9, 1e-9, y1 - y0)
    xc = x0 + t * (x1 - x0)
    lo = np.where(cross, xc, np.inf).min(1)
    hi = np.where(cross, xc, -np.inf).max(1)
    lo[~np.isfinite(lo)] = np.nan
    hi[~np.isfinite(hi)] = np.nan
    return lo, hi


# ============================================================================ head proxy
def _proxy_ellipsoids(k):
    """(name, centre, semi-axes, rotation) in the character frame. Conservative stand-in for
    the head below the hairline (the cranium itself is the shared spec)."""
    x0 = k.x0
    E = [('cranium', k.cr_c.copy(), k.cr_a.copy(), np.eye(3)),
         ('occiput', np.array([x0, 0.012, 1.640]), np.array([0.071, 0.080, 0.068]), np.eye(3)),
         ('jaw', np.array([x0, -0.030, 1.598]), np.array([0.068, 0.066, 0.074]), np.eye(3)),
         ('cheek', np.array([x0, -0.015, 1.615]), np.array([0.0745, 0.050, 0.055]), np.eye(3)),
         ('temple', np.array([x0, -0.036, 1.645]), np.array([0.0745, 0.042, 0.031]), np.eye(3)),
         ('neck', np.array([x0, 0.010, 1.470]), np.array([0.063, 0.057, 0.130]), np.eye(3))]
    # ears from the landmarks (visible lower ear; the top is hidden under the hair)
    depth = 1.408
    for key in ('ear_R', 'ear_L'):
        e = k.L[key]
        pts = np.array(e['outer'] + [e['attach_top'], e['attach_bottom']], float)
        side = -1.0 if key == 'ear_R' else 1.0
        outer = pts[np.argmax(pts[:, 0] * side)]
        att = np.array(e['attach_top'], float)
        po = C.backproject([outer], [depth])[0]
        pa = C.backproject([att], [depth])[0]
        bot = C.backproject([pts[np.argmax(pts[:, 1])]], [depth])[0]
        z_bot = bot[2]
        z_top = z_bot + 0.062
        xc = 0.5 * (po[0] + pa[0])
        E.append((key, np.array([xc, 0.012, 0.5 * (z_top + z_bot)]),
                  np.array([abs(po[0] - pa[0]) * 0.5 + 0.006, 0.025, 0.5 * (z_top - z_bot) + 0.002]), np.eye(3)))
    return E


def _ell_sdf(p, c, a, R):
    q = (p - c) @ R
    k0 = np.linalg.norm(q / a, axis=-1)
    k1 = np.linalg.norm(q / (a * a), axis=-1)
    return k0 * (k0 - 1.0) / np.maximum(k1, 1e-9)


def proxy_field(k, p, sigma=0.0025):
    f = 0.0
    for _, c, a, R in k.ells:
        f = f + np.exp(-np.clip(_ell_sdf(p, c, a, R), -0.05, 0.1) / sigma)
    return f


def _ray_ell_exit(o, d, c, a, R):
    """Exit distance of rays o + t d from an ellipsoid (NaN if missed)."""
    ol = ((o - c) @ R) / a
    dl = (d @ R) / a
    A = np.sum(dl * dl, -1)
    B = 2 * np.sum(ol * dl, -1)
    Cc = np.sum(ol * ol, -1) - 1.0
    disc = B * B - 4 * A * Cc
    t = (-B + np.sqrt(np.maximum(disc, 0))) / (2 * A)
    return np.where(disc >= 0, t, np.nan)


def r_in(k, dirs):
    """Distance from O along unit dirs (N, 3) to the smooth proxy surface (outermost crossing)."""
    dirs = np.atleast_2d(dirs)
    o = np.broadcast_to(k.O, dirs.shape)
    t_hard = np.zeros(len(dirs))
    for _, c, a, R in k.ells:
        t = _ray_ell_exit(o, dirs, c, a, R)
        t_hard = np.fmax(t_hard, np.nan_to_num(t, nan=0.0))
    # smooth union bulges at most a few mm outside the hard union: march inward from there
    hi = t_hard + 0.008
    lo = np.maximum(t_hard - 0.001, 0.0)
    for _ in range(16):
        mid = 0.5 * (lo + hi)
        ins = proxy_field(k, k.O + dirs * mid[:, None]) >= 1.0
        lo = np.where(ins, mid, lo)
        hi = np.where(ins, hi, mid)
    return 0.5 * (lo + hi)


def cranium_level(k, P):
    """Scaled radius of P in the cranium ellipsoid (1 = on its surface)."""
    return np.linalg.norm((np.atleast_2d(P) - k.cr_c) / k.cr_a, axis=-1)


# ============================================================================ envelope (loft)
# outline used for the loft: the photo's hair_outline with the ear-level steps replaced by the
# hanging outer curtain (the inner, longer layers make the steps; see z_bottom()).
def _loft_outline(k):
    pts = [tuple(p) for p in k.L['hair_outline']['points']]
    i0 = pts.index((357, 700))
    i1 = pts.index((779, 735))
    return ([(372, 990), (372, 893), (374, 850), (370, 810), (362, 790), (358, 750)] + pts[i0:i1 + 1]
            + [(772, 765), (760, 800), (752, 850), (748, 893), (748, 990)])


# side profile thickness over the cranium's sagittal ellipse (parametric angle psi: 0 = top,
# -90 = front, +90 = back): fringe ~4 mm on the brow, ~23 mm on top/crown
SAG_PSI = [-110, -100, -90, -80, -70, -60, -50, -40, -25, -10, 0, 20, 40, 60, 80, 100]
SAG_T = [0.0050, 0.0045, 0.0042, 0.0050, 0.0075, 0.0110, 0.0145, 0.0170, 0.0200, 0.0225,
         0.0235, 0.0240, 0.0240, 0.0230, 0.0222, 0.0222]
BACK_HANG_Z = [1.480, 1.520, 1.550, 1.580, 1.610, 1.640]
BACK_HANG_Y = [0.082, 0.085, 0.090, 0.099, 0.108, 0.1140]
LOFT_N = 2.3
END_TAPER = 0.55        # thickness lost toward the ends in front of the ears (see radii)


def _sagittal(k, zs, dt_top=0.0):
    cy0, cz0 = k.cr_c[1], k.cr_c[2]
    ay, az = k.cr_a[1], k.cr_a[2]
    psi = np.radians(np.linspace(-110, 100, 841))
    py = cy0 + ay * np.sin(psi)
    pz = cz0 + az * np.cos(psi)
    n = _norm(np.stack([np.sin(psi) / ay, np.cos(psi) / az], -1))
    t = np.interp(np.degrees(psi), SAG_PSI, SAG_T) + dt_top * np.cos(psi).clip(0) ** 2
    sy, sz = py + n[:, 0] * t, pz + n[:, 1] * t
    top = int(np.argmax(sz))
    fz, fy = sz[:top + 1], sy[:top + 1]
    o = np.argsort(fz)
    yF = np.interp(zs, fz[o], fy[o])
    zf_min = fz.min()
    yF = np.where(zs < zf_min, fy[o][0] - 0.004 * _ss(zf_min, zf_min - 0.06, zs), yF)
    bz, by = sz[top:], sy[top:]
    o = np.argsort(bz)
    yB = np.interp(zs, bz[o], by[o])
    zb_min = bz.min()
    yB_hang = np.interp(zs, BACK_HANG_Z, BACK_HANG_Y)
    w = _ss(zb_min + 0.03, zb_min, zs)
    yB = np.where(zs < zb_min + 0.03, yB * (1 - w) + yB_hang * w, yB)
    yB = np.where(zs < zb_min, yB_hang, yB)
    return yF, yB, float(sz[top]), float(sy[top])


def _coronal(k, zs, cy):
    poly = _loft_outline(k)
    pts = np.stack([np.full_like(zs, k.x0), cy, zs], -1)
    uv, depth = C.project(pts)
    lo, hi = _poly_row_extents(poly, uv[:, 1])
    cx = uv[:, 0].mean()
    xl = C.backproject(np.stack([np.nan_to_num(lo, nan=cx), uv[:, 1]], -1), depth)[:, 0]
    xr = C.backproject(np.stack([np.nan_to_num(hi, nan=cx), uv[:, 1]], -1), depth)[:, 0]
    aL = np.where(np.isnan(lo), 0.0, k.x0 - xl)
    aR = np.where(np.isnan(hi), 0.0, xr - k.x0)
    fr = np.array(FIT_ROWS, float)
    sL = np.interp(uv[:, 1], fr[:, 0], fr[:, 1])
    sR = np.interp(uv[:, 1], fr[:, 0], fr[:, 2])
    return np.maximum(aL, 0.0), np.maximum(aR, 0.0), uv[:, 1], sL, sR


def _profiles(k):
    """Loft profiles on a fine z grid: aL, aR (x half-widths from x0), cy, b (front/back)."""
    if hasattr(k, 'prof'):
        return k.prof
    zs = np.arange(1.480, 1.800, 0.00025)
    yF, yB, zt_s, _ = _sagittal(k, zs)
    aL, aR, v, sL, sR = _coronal(k, zs, 0.5 * (yF + yB))
    has = (aL > 0) & (aR > 0)
    zt_c = float(zs[np.nonzero(has)[0].max()])
    # make the side profile's top meet the outline's top (one correction is enough)
    yF, yB, zt_s, _ = _sagittal(k, zs, dt_top=zt_c - zt_s)
    cy = 0.5 * (yF + yB)
    aL, aR, v, sL, sR = _coronal(k, zs, cy)
    z_top = min(zt_s, zt_c)
    valid = zs <= z_top
    b = np.where(valid, np.maximum(0.5 * (yB - yF), 0.0), 0.0)
    k.prof = dict(zs=zs, aL=np.where(valid, aL, 0), aR=np.where(valid, aR, 0), sL=sL, sR=sR, yF=yF, yB=yB,
                  cy=cy, b=b, z_top=z_top, z_top_sag=zt_s, z_top_cor=zt_c, n=LOFT_N, v=v)
    return k.prof


def loft_inside(k, p):
    pr = _profiles(k)
    zs = pr['zs']
    z = p[:, 2]
    aL = np.interp(z, zs, pr['aL'], left=0, right=0)
    aR = np.interp(z, zs, pr['aR'], left=0, right=0)
    b = np.interp(z, zs, pr['b'], left=0, right=0)
    cy = np.interp(z, zs, pr['cy'])
    dx = p[:, 0] - k.x0
    dy = p[:, 1] - cy
    # the photo fit (FIT_ROWS) shapes the silhouette band; behind it the scale fades out so the
    # back keeps the hanging shape (no ledge where the side curtain steps in below the ears)
    wfit = np.where(dy < 0.02, 1.0, np.exp(-((dy - 0.02) / 0.05) ** 2))
    aL = aL * (1.0 + (np.interp(z, zs, pr['sL']) - 1.0) * wfit)
    aR = aR * (1.0 + (np.interp(z, zs, pr['sR']) - 1.0) * wfit)
    ax = np.where(dx < 0, aL, aR)
    ok = (ax > 1e-5) & (b > 1e-5)
    n = pr['n']
    val = (np.abs(dx) / np.maximum(ax, 1e-5)) ** n + (np.abs(dy) / np.maximum(b, 1e-5)) ** n
    return ok & (val <= 1.0)


def r_loft(k, dirs):
    dirs = np.atleast_2d(dirs)
    N = len(dirs)
    # march inward from outside, then bisect
    t_in = np.full(N, np.nan)
    tt = 0.22
    while tt > 0.0:
        todo = np.isnan(t_in)
        ins = loft_inside(k, k.O + dirs[todo] * tt)
        sub = np.nonzero(todo)[0][ins]
        t_in[sub] = tt
        if not np.isnan(t_in).any():
            break
        tt -= 0.003
    t_in = np.nan_to_num(t_in, nan=0.0)
    lo, hi = t_in, t_in + 0.003
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        ins = loft_inside(k, k.O + dirs * mid[:, None])
        lo = np.where(ins, mid, lo)
        hi = np.where(ins, hi, mid)
    return 0.5 * (lo + hi)


def radii(k, dirs):
    """(R_lo, R_out) along dirs: inner hair surface (proxy + clearance) and outer envelope."""
    dirs = np.atleast_2d(dirs)
    ri = r_in(k, dirs)
    P_in = k.O + dirs * ri[:, None]
    # forehead weight: in front, below the hairline region
    az, el = azel(k, P_in)
    w_fore = _ss(55.0, 30.0, np.abs(az)) * _ss(1.640, 1.660, P_in[:, 2]) * _ss(1.765, 1.740, P_in[:, 2])
    clear = CLEAR + (CLEAR_FRINGE - CLEAR) * w_fore * _ss(1.72, 1.69, P_in[:, 2])
    lo = ri + clear
    out = r_loft(k, dirs)
    # over the forehead the fringe lies on the skin: thickness 4 mm at the brow -> 16 mm higher up
    zf = P_in[:, 2]
    t_fore = 0.0035 + 0.0125 * _ss(1.692, 1.748, zf)
    out = out - w_fore * np.maximum(0.0, out - (lo + t_fore))
    # in front of the ears the last ~3 cm above the outer layers' end line lie closer to the head:
    # the hair thins toward its ends instead of ending as a thick slab with a flat underside (the
    # bowl-cut look); behind the ear (the photo's side outline) the volume is kept
    Po = k.O + dirs * out[:, None]
    az_o, _ = azel(k, Po)
    a_o = np.abs(az_o)
    w_t = _ss(38.0, 52.0, a_o) * _ss(88.0, 78.0, a_o) * _ss(SIDEBURN_Z + 0.032, SIDEBURN_Z + 0.002, Po[:, 2])
    out = lo + (out - lo) * (1.0 - END_TAPER * w_t)
    t_min = 0.0030 + 0.003 * (1 - w_fore)
    out = np.maximum(out, lo + t_min)
    # below the ears the head curves in to the neck but hair hangs straight down: the layers
    # keep at most T_HANG of thickness under the outer surface there (roots are all higher up)
    zo = (k.O + dirs * out[:, None])[:, 2]
    t_cap = T_HANG + (0.080 - T_HANG) * _ss(1.600, 1.650, zo)
    lo = np.maximum(lo, out - t_cap)
    return lo, out


def layer_point(k, dirs, h):
    lo, out = radii(k, dirs)
    r = lo + np.asarray(h) * (out - lo)
    return k.O + dirs * r[:, None], lo, out


def envelope_normal(k, dirs, eps=0.012):
    """Outward normal of the outer envelope at dirs (finite differences on the sphere)."""
    dirs = _norm(np.atleast_2d(dirs))
    ref = np.where(np.abs(dirs[:, 2:3]) < 0.9, np.array([[0, 0, 1.0]]), np.array([[1.0, 0, 0]]))
    t1 = _norm(np.cross(dirs, ref))
    t2 = np.cross(dirs, t1)
    allp = np.concatenate([dirs, _norm(dirs + eps * t1), _norm(dirs + eps * t2)])
    _, out = radii(k, allp)
    n = len(dirs)
    P0 = allp[:n] * out[:n, None]
    P1 = allp[n:2 * n] * out[n:2 * n, None]
    P2 = allp[2 * n:] * out[2 * n:, None]
    nn = _norm(np.cross(P1 - P0, P2 - P0))
    flip = np.sum(nn * dirs, -1) < 0
    nn[flip] *= -1
    return nn


# ============================================================================ hair region
def hairline_el(az):
    """Hairline elevation (deg) around O as a function of azimuth (deg): male hairline ~67 mm
    above the eyes, receding temples, sideburns to the ear top, around the ears, low nape."""
    tab_a = [0, 15, 30, 40, 50, 58, 66, 72, 78, 84, 92, 102, 110, 120, 135, 155, 180]
    tab_e = [39, 40, 44, 43, 33, 20, 5, -12, -14, 2, 6, 4, -18, -32, -44, -52, -55]
    return np.interp(np.abs(az), tab_a, tab_e)


# Lowest z of the outer layers' ends by |azimuth| (before each clump's own shortening). In front of
# the ear the sideburn rule in region_ok ends the hair (the photo shows it down to the ear top
# there); behind the ear the outer layers hang where the photo's outline steps in (Kyle's right
# ~1.598, photo left; Kyle's left ~1.624, photo right) and fall further down the back, so the
# outline steps down from the ear instead of running level around the head. The pinna itself is
# handled by region_ok (the hair falls over its top only).
OUT_AZ = [0, 80, 95, 110, 125, 145, 165, 180]
OUT_RIGHT = [1.612, 1.612, 1.602, 1.594, 1.584, 1.570, 1.562, 1.560]   # az < 0
OUT_LEFT = [1.626, 1.626, 1.626, 1.620, 1.598, 1.576, 1.564, 1.560]    # az > 0
# inner, longer layers: below the ears and down the nape (the hood clip / NAPE_FLOOR ends them)
IN_AZ = [0, 85, 100, 112, 130, 150, 180]
IN_Z = [1.600, 1.600, 1.540, 1.534, 1.536, 1.540, 1.542]
SIDEBURN_Z = 1.629      # in front of the pinna (photo: the hair reaches the ear top there)


def z_bottom(k, P, h):
    """Lowest z a strand of layer h may reach, before its clump's shortening (region_ok)."""
    az, _ = azel(k, P)
    a = np.abs(az)
    inner = np.interp(a, IN_AZ, IN_Z)
    if k.hood is None:          # no hood in the scene to clip against: a fixed nape floor
        inner = np.where(a >= 100.0, np.maximum(inner, NAPE_FLOOR), inner)
    outer = np.where(az < 0, np.interp(a, OUT_AZ, OUT_RIGHT), np.interp(a, OUT_AZ, OUT_LEFT))
    w = _ss(0.72, 0.86, h)
    return inner * (1 - w) + outer * w


def region_ok(k, P, h, jit, ero, with_reason=False, zoff=None):
    """Strand points allowed? P (N, 3), h layer (N,), jit 0..1 (N,), ero skin-stack index (N,),
    zoff (N,) the strand's clump shortening of its end heights (m, >= 0)."""
    N = len(P)
    zo = np.zeros(N) if zoff is None else np.asarray(zoff, float)
    uv, _ = C.project(posed(k, P))
    iu = np.floor(uv[:, 0]).astype(int)
    iv = np.floor(uv[:, 1]).astype(int)
    inimg = (iu >= 0) & (iu < C.IMG_W) & (iv >= 0) & (iv < C.IMG_H)
    iu_c = np.clip(iu, 0, C.IMG_W - 1)
    iv_c = np.clip(iv, 0, C.IMG_H - 1)
    # over the forehead the tips follow the clump pattern; elsewhere a per-strand jitter
    dxa = np.abs(P[:, 0] - k.x0)
    fz = (dxa < 0.062) & (P[:, 2] > 1.655) & (P[:, 1] < -0.04)
    n_e = len(SKIN_ERODE)
    fp = _fringe_points(uv[:, 0])
    ero = np.where(fz, np.minimum(fp + (ero > 3), n_e - 1), np.minimum(ero, 3))
    # inner layers stop just above the fringe's edge (FRINGE_INNER_STOP)
    inner_fr = fz & (np.asarray(h) < 0.74)
    ero = np.where(inner_fr, n_e + (fp < 2).astype(int), ero)
    skin = np.zeros(N, bool)
    for e in range(len(k.skin_stack)):
        sel = ero == e
        if sel.any():
            skin[sel] = k.skin_stack[e][iv_c[sel], iu_c[sel]] & inimg[sel]
    dx = np.abs(P[:, 0] - k.x0)
    y_cut = np.where(dx < 0.070, 0.0, 0.030)
    skin_hit = skin & (P[:, 1] < y_cut)
    ok = ~skin_hit
    az_, _ = azel(k, P)
    a_ = np.abs(az_)
    # where the photo camera sees the side outline step in (|az| ~90-115) the clumps vary less, so
    # the step stays at the photo's height
    zo = zo * (1.0 - 0.6 * _ss(84.0, 94.0, a_) * _ss(122.0, 112.0, a_))
    eg = k.ear_geom
    side = (P[:, 0] >= k.x0).astype(int)
    yf, yb = eg['y_front'][side], eg['y_back'][side]
    # sideburns: in front of the pinna the hair ends on a diagonal, higher toward the temple. The
    # photo sees this edge (projected onto the ear top and the face's edge), so the clumps vary only
    # by their pointed tips here; these are natural (frayed) ends, not photo edges
    # (the photo sees this edge at a grazing angle over the temple and the ear top: the inner layers
    # keep the line, only the outer layers' clumps may end up to ~17 mm higher - ragged, not level)
    zcap = 0.005 + 0.012 * _ss(0.76, 0.86, np.asarray(h, float))
    z_sb = SIDEBURN_Z + 0.004 * _ss(yf - 0.004, yf - 0.038, P[:, 1]) + np.minimum(zo, zcap) - jit * 0.006
    ok &= ~((P[:, 1] < yf - 0.003) & (P[:, 2] < z_sb) & (dx > 0.045))
    # beside the pinna the hair falls over the top of the ear only (the photo shows each ear below
    # ~1.63), so the ear is clear from the side as well; the curtain hangs lower behind the pinna
    z_ear = np.where(side == 1, 1.626, 1.632) + np.minimum(zo, zcap) - jit * 0.004
    ok &= ~((P[:, 1] >= yf - 0.003) & (P[:, 1] < yb + 0.005) & (dx > eg['dx_in'][side] - 0.008) & (P[:, 2] < z_ear))
    jamp = 0.010 - 0.005 * _ss(84.0, 94.0, a_) * _ss(122.0, 112.0, a_)
    ok &= P[:, 2] >= z_bottom(k, P, h) + zo - jit * jamp
    if with_reason:
        return ok, skin_hit
    return ok


# ============================================================================ flow field
# lateral sweep of the fringe (+ = toward +X / photo right) by azimuth: most of the fringe sweeps
# toward photo left, the hair right of the part falls over Kyle's left brow toward the temple
SWEEP_AZ = [-60, -40, -20, 0, 12, 20, 26, 31, 36, 44, 55]
SWEEP_VX = [-0.08, -0.40, -0.85, -1.10, -1.25, -1.30, -1.20, -0.75, -0.20, 0.0, 0.0]


def flow(k, P, rng_phase):
    d = _norm(P - k.O)
    ez = np.array([0.0, 0.0, 1.0])
    ex = np.array([1.0, 0.0, 0.0])
    w = _norm(k.whorl - k.O)
    a = _norm(np.sum(d * w, -1, keepdims=True) * d - w)          # away from the crown whorl
    g = _norm(-ez + np.sum(d * ez, -1, keepdims=True) * d)        # down along the surface
    z = P[:, 2]
    az, el = azel(k, P)
    wg = 0.15 + 2.2 * _ss(1.745, 1.640, z)
    # less gravity on the forehead: the fringe follows the head shape
    front = _ss(60.0, 25.0, np.abs(az)) * _ss(1.650, 1.675, z)
    wg = wg * (1 - 0.6 * front)
    v = a + wg[:, None] * g
    # fringe sweep: toward photo left (-X) left of the part, toward photo right (+X) right of it
    tx = _norm(ex - np.sum(d * ex, -1, keepdims=True) * d)
    fringe = _ss(55.0, 30.0, np.abs(az)) * _ss(1.655, 1.685, z) * _ss(1.748, 1.718, z)
    vx = np.interp(az, SWEEP_AZ, SWEEP_VX)
    # right of the part the ends curl toward the temple over Kyle's left brow
    vx = vx + 0.70 * _ss(30.0, 40.0, az) * _ss(1.715, 1.680, z)
    v = v + (fringe * vx)[:, None] * tx
    # temples: side hair sweeps a little forward toward the face
    temple = _ss(30.0, 55.0, np.abs(az)) * _ss(110.0, 85.0, np.abs(az)) * _ss(1.60, 1.70, z)
    fwd = _norm(-np.array([0, 1.0, 0]) + np.sum(d * np.array([0, 1.0, 0]), -1, keepdims=True) * d)
    v = v + 0.30 * temple[:, None] * fwd
    # open the part: push strands off the wedge centre line (front of the forehead only)
    uv, _ = C.project(posed(k, P))
    (ax_, ay_), (bx_, by_) = WEDGE
    ab = np.array([bx_ - ax_, by_ - ay_])
    L2 = float(ab @ ab)
    tpar = np.clip(((uv[:, 0] - ax_) * ab[0] + (uv[:, 1] - ay_) * ab[1]) / L2, -0.15, 1.1)
    px_ = ax_ + tpar * ab[0]
    dperp = ((uv[:, 0] - ax_) * ab[1] - (uv[:, 1] - ay_) * ab[0]) / math.sqrt(L2)   # >0: right/up side
    half = WEDGE_HALF[0] + (WEDGE_HALF[1] - WEDGE_HALF[0]) * np.clip(tpar, 0, 1)
    near = (np.abs(dperp) < half + 5.0) & (tpar > -0.1) & (tpar < 1.05) & (P[:, 1] < -0.03)
    push = np.where(near, np.clip(1.0 - np.abs(dperp) / (half + 5.0), 0, 1) * 2.2, 0.0)
    v = v + (np.sign(dperp + 1e-6) * push)[:, None] * tx
    # gentle per-strand meander (smooth in z), tangent to the surface
    m = np.sin(z * 180.0 + rng_phase[:, 0]) * 0.18 + np.sin(z * 410.0 + rng_phase[:, 1]) * 0.07
    side_t = _norm(np.cross(d, _norm(v)))
    v = v + m[:, None] * side_t
    v = v - np.sum(v * d, -1, keepdims=True) * d
    return _norm(v)


# ============================================================================ strands
def _fib_dirs(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], -1)


def _poisson(points, n, dmin, rng):
    """Greedy blue-noise subset of points (M, 3): random order, keep if >= dmin from kept."""
    order = rng.permutation(len(points))
    kept = []
    kp = np.zeros((0, 3))
    for i in order:
        p = points[i]
        if len(kp) and np.min(np.sum((kp - p) ** 2, 1)) < dmin * dmin:
            continue
        kept.append(i)
        kp = np.vstack([kp, p])
        if len(kept) >= n:
            break
    return np.array(kept, int)


def scalp_candidates(k, n=24000, seed=SEED):
    """Scalp points inside the hairline (roots), with their distance above the hairline (m)."""
    rng = np.random.default_rng(seed)
    D = _fib_dirs(n)
    D = _norm(D + rng.normal(0, 0.004, D.shape))
    S = k.O + D * r_in(k, D)[:, None]
    az, el = azel(k, S)
    hl = hairline_el(az) + rng.normal(0, 1.2, len(az))
    keep = el >= hl
    # radius at the hairline (approx) for metric distance above it
    dist = np.radians(el - hairline_el(az)) * np.linalg.norm(S - k.O, axis=1)
    return S[keep], D[keep], dist[keep]


def grow_strands(k, roots_d, h, L, jit, ero, seed, max_len=0.20, rise=None, zoff=None, guide=None, pull=None):
    """Integrate strands (vectorised). Returns list of (M_i, 3) polylines.

    zoff (N,): the strand's end-height shortening (region_ok). guide (N, nsteps, 3) + pull (N,): the
    clump guide's polyline per step (NaN past its end) and the tip convergence toward it: each step
    turns the strand's direction (from O) toward the guide point at the same step, by a fraction
    that ramps up along the strand, then re-projects onto the strand's own layer."""
    rng = np.random.default_rng(seed)
    N = len(roots_d)
    nsteps = int(max_len / STEP) + 2
    phase = rng.uniform(0, 2 * np.pi, (N, 2))
    zoff = np.zeros(N) if zoff is None else np.asarray(zoff, float)
    P0, lo0, out0 = layer_point(k, roots_d, np.zeros(N))
    T0 = out0 - lo0
    L_rise = 0.012 + 1.1 * h * T0 if rise is None else rise
    pts = np.full((N, nsteps, 3), np.nan)
    pts[:, 0] = P0
    P = P0.copy()
    alive = np.ones(N, bool)
    crisp = np.zeros(N, bool)
    s = np.zeros(N)
    count = np.ones(N, int)
    for i in range(1, nsteps):
        idx = np.nonzero(alive)[0]
        if len(idx) == 0:
            break
        v = flow(k, P[idx], phase[idx])
        Pn = P[idx] + STEP * v
        sn = s[idx] + STEP
        f = np.clip(sn / L_rise[idx], 0, 1)
        hh = h[idx] * (1 - (1 - f) ** 2)
        dn = _norm(Pn - k.O)
        if guide is not None and i < guide.shape[1]:
            g = guide[idx, i]
            has = np.isfinite(g[:, 0])
            if has.any():
                a = pull[idx] * _ss(0.0, CLUMP_RAMP, sn) * (STEP / CLUMP_LEN)
                a = np.where(has, np.clip(a, 0.0, 0.5), 0.0)
                dg = _norm(np.where(has[:, None], g, k.O + dn) - k.O)
                dn = _norm(dn + (dg - dn) * a[:, None])
        Pn, _, _ = layer_point(k, dn, hh)
        ok, sk = region_ok(k, Pn, h[idx], jit[idx], ero[idx], with_reason=True, zoff=zoff[idx])
        ok &= sn <= L[idx]
        crisp[idx[sk]] = True
        # partial last step for strands that just left the region (sharp, accurate edges)
        bad = idx[~ok]
        if len(bad):
            Pa = P[bad]
            Pb = Pn[~ok]
            lo_f = np.zeros(len(bad))
            hi_f = np.ones(len(bad))
            for _ in range(5):
                mf = 0.5 * (lo_f + hi_f)
                Pm = Pa + (Pb - Pa) * mf[:, None]
                okm = region_ok(k, Pm, h[bad], jit[bad], ero[bad], zoff=zoff[bad]) & (s[bad] + STEP * mf <= L[bad])
                lo_f = np.where(okm, mf, lo_f)
                hi_f = np.where(okm, hi_f, mf)
            add = lo_f > 0.15
            sel = bad[add]
            pts[sel, count[sel]] = Pa[add] + (Pb[add] - Pa[add]) * lo_f[add, None]
            count[sel] += 1
        good = idx[ok]
        pts[good, count[good]] = Pn[ok]
        count[good] += 1
        P[good] = Pn[ok]
        s[good] = sn[ok]
        alive[bad] = False
    grow_strands.crisp = crisp
    return [pts[i, :count[i]] for i in range(N)]


def _smooth_polyline(p, iters=2):
    p = p.copy()
    for _ in range(iters):
        if len(p) < 3:
            break
        p[1:-1] = 0.25 * p[:-2] + 0.5 * p[1:-1] + 0.25 * p[2:]
    return p


def _resample(p, n):
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    s = np.linspace(0, cum[-1], n + 1)
    return np.stack([np.interp(s, cum, p[:, j]) for j in range(3)], -1), cum[-1]


def make_clumps(k, S, D, dist):
    """Clump guides: blue-noise roots over the scalp, grown like an outer-layer strand (each clump
    with its own end shortening). Returns the guides' roots, per-step polylines and tones."""
    rng = np.random.default_rng(SEED + 333)
    sel = _poisson(S, N_CLUMPS, CLUMP_DMIN, rng)
    n = len(sel)
    allow = 0.18 + 0.82 * _ss(0.004, 0.040, dist[sel])
    hg = np.minimum(0.80, np.maximum(allow, 0.6 * allow))
    Lg = rng.uniform(0.150, 0.190, n)
    zoff = CLUMP_ZOFF_MAX * rng.random(n) ** 2          # most clumps reach the bottom, some end higher
    tone = np.clip(1.0 + rng.normal(0.0, CLUMP_TONE_SD, n), 0.55, 1.55)
    lines = grow_strands(k, D[sel], hg, Lg, rng.random(n) * 0.5, np.ones(n, int), seed=SEED + 444, zoff=zoff)
    nsteps = int(0.20 / STEP) + 2
    G = np.full((n, nsteps, 3), np.nan)
    for i, pl in enumerate(lines):
        m = min(len(pl), nsteps)
        G[i, :m] = pl[:m]
    return dict(S=S[sel], D=D[sel], G=G, zoff=zoff, tone=tone)


def make_strands(k):
    """All strands: list of dicts (points, layer, width, kind, twist, clump tone, ...)."""
    rng = np.random.default_rng(SEED)
    S, D, dist = scalp_candidates(k)
    CL = make_clumps(k, S, D, dist)
    make_strands.clumps = CL
    strands = []
    for li, (name, hr, wr, kind, twist, nstr, dmin, lr) in enumerate(LAYERS):
        sel = _poisson(S, nstr, dmin, np.random.default_rng(SEED + 17 * li))
        n = len(sel)
        d = D[sel]
        h = rng.uniform(*hr, n)
        # layering: roots near the hairline lie underneath (low h)
        allow = 0.18 + 0.82 * _ss(0.004, 0.040, dist[sel])
        h = np.minimum(h, np.maximum(allow, hr[0] * allow))
        L = rng.uniform(*lr, n)
        jit = rng.random(n)
        ero = rng.choice(6, n, p=[0.30, 0.22, 0.18, 0.14, 0.10, 0.06])
        # clump membership: the guide nearest the root
        d2 = np.sum((S[sel][:, None, :] - CL['S'][None, :, :]) ** 2, -1)
        ci = np.argmin(d2, 1)
        r_root = np.sqrt(d2[np.arange(n), ci])
        az_r, el_r = azel(k, S[sel])
        pull = CLUMP_PULL[li] * _ss(0.022, 0.012, r_root)
        # weaker for the fringe's roots (photo-traced edge) and for the roots above the temples
        # (their strands are seen at a grazing angle: gaps between clumps would read as holes)
        w_fr = _ss(50.0, 35.0, np.abs(az_r)) * _ss(60.0, 48.0, el_r)
        w_te = _ss(35.0, 50.0, np.abs(az_r)) * _ss(100.0, 85.0, np.abs(az_r)) * _ss(40.0, 28.0, el_r)
        pull *= (1.0 - (1.0 - FRINGE_PULL) * w_fr) * (1.0 - (1.0 - TEMPLE_PULL) * w_te)
        # and on the very top, where the photo camera's top silhouette grazes the hair (gaps between
        # clumps there dip the outline down to the cap)
        pull *= 1.0 - 0.6 * _ss(58.0, 70.0, el_r)
        # and for the curtain hanging beside and behind the ears (low roots at the sides/back): its
        # gaps read as see-through hair in three.js (alpha-tested, mip-mapped cards)
        pull *= 1.0 - 0.6 * _ss(80.0, 100.0, np.abs(az_r)) * _ss(28.0, 8.0, el_r)
        # (at the back the inner layers vary as much as the outer ones: a ragged nape, not a bob)
        f_layer = CLUMP_ZOFF_LAYER[li] + (1.0 - CLUMP_ZOFF_LAYER[li]) * 0.8 * _ss(110.0, 140.0, np.abs(az_r))
        zoff = CL['zoff'][ci] * f_layer + CLUMP_TIP_DZ * r_root * (0.4, 0.7, 1.0, 1.0)[li]
        lines = grow_strands(k, d, h, L, jit, ero, seed=SEED + 101 * li, zoff=zoff, guide=CL['G'][ci], pull=pull)
        crisp = grow_strands.crisp
        # tone: per clump, lighter on the clump's crest (strands rooted near its guide)
        crest = np.exp(-(r_root / 0.005) ** 2)
        tone = CL['tone'][ci] * (0.75 + 0.60 * crest) * (1.0 + rng.normal(0.0, 0.07, n))
        for j, pl in enumerate(lines):
            if len(pl) < 5:
                continue
            strands.append(dict(p=_smooth_polyline(pl), layer=li, h=float(h[j]),
                                width=float(rng.uniform(*wr)), kind=kind,
                                twist=float(rng.uniform(-twist, twist)), var=int(rng.integers(0, 4)),
                                crisp=bool(crisp[j]), tone=float(tone[j]), clump=int(ci[j])))
    strands += make_guide_clumps(k, rng)
    strands += make_flyaways(k, rng)
    return strands


# Hand-traced fringe clumps (photo px, root -> tip): the clump right of the part that curls
# down-left to a point, and the piece over Kyle's left brow that falls and turns to the temple.
GUIDES = [
    # points, width px, cards, h range, kind  (traced on masks/hair.png: the clump's left edge runs
    # along the part (642, 583) -> (603, 613) -> tip (601, 644); its lower edge at y ~652 for x
    # 618-668, ~660 to x 690, then down the temple x 690 -> 712, y 660 -> 720)
    # (width = the clump's full width in px, card widths included)
    # (dense strips: medium ones thinned out under three.js alpha-test + mip-mapping)
    ([(718, 540), (692, 561), (667, 581), (643, 600), (622, 620), (607, 642)], 26.0, 9, (0.86, 0.99), 'dense'),
    ([(724, 546), (704, 572), (682, 598), (660, 622), (640, 641), (626, 651)], 28.0, 8, (0.84, 0.97), 'dense'),
    ([(712, 552), (700, 585), (688, 614), (676, 638), (665, 656)], 26.0, 7, (0.84, 0.97), 'dense'),
    ([(714, 556), (706, 595), (697, 626), (689, 650), (684, 664)], 22.0, 5, (0.84, 0.97), 'dense'),
    ([(706, 548), (702, 600), (700, 640), (701, 666), (706, 690), (713, 712)], 24.0, 7, (0.84, 0.98), 'dense'),
]
GUIDE_CARD_W = (0.0050, 0.0070)     # m (~9-13 px at the photo's scale)


def ray_to_layer(k, uv, h, t0=1.15, t1=1.55, step=0.001):
    """First intersection of the photo pixel ray with the layer surface h (front side), in the
    canonical (unposed) frame."""
    d = (C.pixel_ray([uv]) @ k.pose_M)[0]
    cam = unposed(k, C.CAM_CHAR)[0]
    ts = np.arange(t0, t1, step)
    P = cam + ts[:, None] * d
    dirs = _norm(P - k.O)
    lo, out = radii(k, dirs)
    f = np.linalg.norm(P - k.O, axis=1) - (lo + h * (out - lo))
    i = np.nonzero(f < 0)[0]
    if len(i) == 0:
        return None
    i = i[0]
    a, b = ts[max(i - 1, 0)], ts[i]
    for _ in range(12):
        m = 0.5 * (a + b)
        Pm = cam + m * d
        dm = _norm((Pm - k.O)[None])
        lo, out = radii(k, dm)
        fm = np.linalg.norm(Pm - k.O) - (lo[0] + h * (out[0] - lo[0]))
        a, b = (m, b) if fm > 0 else (a, m)
    return cam + 0.5 * (a + b) * d


def make_guide_clumps(k, rng):
    out = []
    for gi, (pts_px, wpx, ncards, hr, kind) in enumerate(GUIDES):
        for c in range(ncards):
            h = rng.uniform(*hr)
            o = (c + 0.5) / ncards - 0.5 + rng.uniform(-0.08, 0.08)
            # offset the traced curve sideways in the image (perpendicular), narrowing to the tip
            P2 = np.array(pts_px, float)
            seg = np.gradient(P2, axis=0)
            nrm2 = np.stack([seg[:, 1], -seg[:, 0]], -1)
            nrm2 /= np.linalg.norm(nrm2, axis=1, keepdims=True)
            sfrac = np.linspace(0, 1, len(P2))
            # card centres spread over the clump's width minus one card width (~10 px)
            P2 = P2 + nrm2 * (o * max(wpx - 10.0, 4.0) * (1.0 - 0.55 * sfrac ** 1.5))[:, None]
            P2[-1] += rng.uniform(-6, 6, 2) * np.array([1.0, 0.5])
            P3 = [ray_to_layer(k, q, h) for q in P2]
            if any(q is None for q in P3):
                continue
            P3 = np.array(P3)
            # densify along the guide, re-projected onto the layer
            tt = np.linspace(0, len(P3) - 1, 6 * (len(P3) - 1) + 1)
            Q = np.stack([np.interp(tt, np.arange(len(P3)), P3[:, j]) for j in range(3)], -1)
            dq = _norm(Q - k.O)
            Q, _, _ = layer_point(k, dq, np.full(len(dq), h))
            # root: continue upstream along the flow from the first guide point
            up = [Q[0]]
            Pc = Q[0][None].copy()
            phase = np.zeros((1, 2))
            for j in range(24):
                vflow = flow(k, Pc, phase)
                Pn = Pc - STEP * 1.6 * vflow
                frac = 1.0 - (j + 1) / 24.0
                hh = h * (1 - (1 - frac) ** 2) if frac < 1 else h
                Pn, _, _ = layer_point(k, _norm(Pn - k.O), np.array([max(hh, 0.0)]))
                up.append(Pn[0])
                Pc = Pn
            strand = np.concatenate([np.array(up[::-1]), Q[1:]])
            # trim by the photo rules (skin in front, sideburns)
            ok = region_ok(k, strand, np.full(len(strand), h), np.zeros(len(strand)), np.zeros(len(strand), int))
            bad = np.nonzero(~ok)[0]
            if len(bad):
                strand = strand[:bad[bad > 10][0]] if (bad > 10).any() else strand
            if len(strand) < 8:
                continue
            out.append(dict(p=_smooth_polyline(strand, 3), layer=3, h=float(h),
                            width=float(rng.uniform(*GUIDE_CARD_W)), kind=kind, twist=0.0,
                            var=int(rng.integers(0, 4)), crisp=True, guide=gi,
                            tone=float(np.clip(1.0 + rng.normal(0.0, 0.08), 0.85, 1.15))))
    return out


def make_flyaways(k, rng):
    """Thin stray strands rising a few mm off the top silhouette: the photo's frizz, mostly at photo
    x 590-700 (a few further left). Each starts under the outer surface, rises steadily and curls a
    little in the surface's tangent plane (free ends, no loops)."""
    out = []
    n_left = max(1, N_FLYAWAY // 4)
    xs_px = np.concatenate([rng.uniform(590, 700, N_FLYAWAY - n_left), rng.uniform(505, 590, n_left)])
    for i, xp in enumerate(xs_px):
        # a root on the top of the scalp, under the silhouette at this x
        x = unposed(k, C.backproject([[xp, 470.0]], [1.39]))[0][0]
        y0 = rng.uniform(-0.020, 0.030)
        d = _norm(np.array([[x - k.x0, y0 - k.O[1], 0.11]]))
        P0, _, _ = layer_point(k, d, np.array([0.80]))
        n = 16
        L = rng.uniform(0.028, 0.060)
        heading = _norm(np.array([rng.uniform(-0.7, 0.7), rng.uniform(-1.0, 0.3), 0.0]))
        up = _norm(P0[0] - k.O)
        heading = _norm(heading - np.dot(heading, up) * up)
        side = np.cross(up, heading)
        curl = rng.uniform(-0.45, 0.45)              # sideways drift at the end, as a fraction of L
        lift = rng.uniform(0.003, 0.007)
        pts = []
        for j in range(n + 1):
            s = j / n
            P = P0[0] + L * (heading * s + side * curl * s * s)
            dd = _norm((P - k.O)[None])
            _, _, out2 = layer_point(k, dd, np.array([1.0]))
            r = out2[0] + lift * s ** 1.4 - 0.005 * (1 - s) ** 3
            pts.append(k.O + dd[0] * r)
        out.append(dict(p=np.array(pts), layer=4, h=1.05, width=float(rng.uniform(0.0015, 0.0020)),
                        kind='fine', twist=0.0, var=int(rng.integers(0, 8)), fly=True, tone=1.0))
    return out


# ============================================================================ cards
def atlas_layout():
    out = []
    x = 0
    for kind, n, w in (('dense', 4, 128), ('medium', 4, 128), ('wispy', 4, 128), ('fine', 8, 64)):
        for i in range(n):
            out.append((kind, i, x, w))
            x += w
    return out


def build_cards(k, strands):
    """Ribbon cards -> verts, quads, uvs (per corner), custom normals (per vertex)."""
    lay = atlas_layout()
    strips = {}
    for kind, i, x, w in lay:
        strips.setdefault(kind, []).append((x, w))
    V, F, UV, NRM, LAY, QS, VS = [], [], [], [], [], [], []
    base = 0
    rng = np.random.default_rng(SEED + 5)
    # pass 1: resample, then all envelope normals in one batch
    qs = []
    for st in strands:
        p = st['p']
        seg = np.linalg.norm(np.diff(p, axis=0), axis=1).sum()
        nseg = int(np.clip(round(seg / 0.0115), 3, 14))
        if st.get('fly'):
            nseg = int(np.clip(round(seg / 0.006), 4, 10))
        qs.append(_resample(p, nseg)[0])
    allq = np.concatenate(qs)
    alln = envelope_normal(k, _norm(allq - k.O))
    # shading normals: the smooth envelope normal, tipped up where the hair hangs (strands
    # scatter like cylinders; a downward-facing Lambert normal makes the lower hair far too dark)
    up = np.array([0.0, 0.0, 1.0])
    alln = _norm(alln + (SHADE_UP_BIAS * _ss(1.70, 1.60, allq[:, 2]))[:, None] * up)
    offs = np.concatenate([[0], np.cumsum([len(q) for q in qs])])
    for si, st in enumerate(strands):
        q = qs[si]
        nseg = len(q) - 1
        t = _norm(np.gradient(q, axis=0))
        nrm = alln[offs[si]:offs[si + 1]]
        if st.get('fly'):
            # flyaways face the camera (they read against the sky)
            to_cam = _norm(C.CAM_CHAR - q)
            nrm = _norm(to_cam - np.sum(to_cam * t, -1, keepdims=True) * t)
        b = _norm(np.cross(t, nrm))
        # twist about the strand tangent (fringe stays flat on the forehead)
        az, _ = azel(k, q)
        flat = _ss(40.0, 20.0, np.abs(az)) * _ss(1.660, 1.690, q[:, 2]) * _ss(1.745, 1.725, q[:, 2])
        ang = np.radians(st['twist']) * (1 - flat)
        nb = np.cross(t, b)
        b = _norm(b * np.cos(ang)[:, None] + nb * np.sin(ang)[:, None])
        s = np.linspace(0, 1, nseg + 1)
        taper = 0.25 if st.get('guide') is not None else 0.45      # the traced clumps keep their width
        wprof = st['width'] * (0.85 + 0.15 * _ss(0.0, 0.12, s)) * (1 - taper * s ** 1.6)
        left = q - b * (0.5 * wprof)[:, None]
        right = q + b * (0.5 * wprof)[:, None]
        verts = np.empty((2 * (nseg + 1), 3))
        verts[0::2] = left
        verts[1::2] = right
        xs, ws = strips[st['kind']][st['var'] % len(strips[st['kind']])]
        u0, u1 = (xs + 3) / ATLAS, (xs + ws - 3) / ATLAS
        if rng.random() < 0.5:
            u0, u1 = u1, u0
        # strands stopped at a photo edge end on the dense part of the strip: under three.js
        # alpha-test 0.3 the strip's frayed last ~20 % vanishes once mip-mapped, which left the
        # fringe 10-30 px short of the photo's edge. The traced clumps right of the part (cut
        # exactly at the mask edge) skip it entirely; the other fringe strands (which may reach a
        # few px over the skin, SKIN_ERODE) keep a little of it
        if st.get('guide') is not None:
            v_end = rng.uniform(0.22, 0.30)
        else:
            v_end = rng.uniform(0.04, 0.12) if st.get('crisp') else 0.0
        vv = 1.0 - s * (1.0 - v_end - 1.0 / ATLAS) - 0.5 / ATLAS
        for i in range(nseg):
            a0, a1, b0, b1 = base + 2 * i, base + 2 * i + 1, base + 2 * i + 3, base + 2 * i + 2
            F.append((a0, a1, b0, b1))
            UV.extend([(u0, vv[i]), (u1, vv[i]), (u1, vv[i + 1]), (u0, vv[i + 1])])
        V.append(verts)
        NRM.append(np.repeat(nrm, 2, axis=0))
        LAY.append(np.full(len(verts), LAYER_SHADE[min(st['layer'], len(LAYER_SHADE) - 1)] * st.get('tone', 1.0)))
        QS.extend([si] * nseg)
        VS.append(np.full(len(verts), si))
        base += len(verts)
    V = np.concatenate(V)
    NRM = np.concatenate(NRM)
    build_cards.layer_shade = np.concatenate(LAY)
    build_cards.quad_strand = np.array(QS, int)
    build_cards.vert_strand = np.concatenate(VS)
    V = _clamp_outside(k, V)
    return V, F, np.array(UV), NRM


def _clamp_outside(k, V, margin=0.0016):
    """Push vertices that dipped into the head (after twist) back out to proxy + margin, and keep
    everything >= margin outside the cranium ellipsoid."""
    d = _norm(V - k.O)
    r = np.linalg.norm(V - k.O, axis=1)
    ri = r_in(k, d)
    need = r < ri + margin
    r2 = np.where(need, ri + margin, r)
    V = k.O + d * r2[:, None]
    # explicit cranium clearance (exact ellipsoid)
    for _ in range(3):
        lv = cranium_level(k, V)
        bad = lv < 1.0 + margin / 0.075
        if not bad.any():
            break
        dd = _norm(V[bad] - k.cr_c)
        # scale out along the ray from the cranium centre to the clearance shell
        q = (V[bad] - k.cr_c) / k.cr_a
        s = (1.0 + margin / 0.070) / np.linalg.norm(q, axis=1)
        V[bad] = k.cr_c + (V[bad] - k.cr_c) * s[:, None]
    return V


# ============================================================================ cap
def _cube_sphere(n):
    verts, quads = [], []
    lin = np.linspace(-1, 1, n + 1)
    U, Vv = np.meshgrid(lin, lin, indexing='ij')
    for axis in range(3):
        for sign in (-1, 1):
            g = np.zeros((n + 1, n + 1, 3))
            o = [a for a in range(3) if a != axis]
            g[..., axis] = sign
            g[..., o[0]] = U if sign > 0 else -U
            g[..., o[1]] = Vv
            start = sum(len(v) for v in verts)
            verts.append(_norm(g.reshape(-1, 3)))
            for i in range(n):
                for j in range(n):
                    a = start + i * (n + 1) + j
                    quads.append((a, a + (n + 1), a + (n + 1) + 1, a + 1))
    Vt = np.concatenate(verts)
    key = np.round(Vt * 1e6).astype(np.int64)
    _, inv, first = None, None, None
    uniq, idx, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    Vu = Vt[idx]
    Q = inv.reshape(-1)[np.array(quads)]
    return Vu, Q


def build_cap(k, strands, n=22):
    """Opaque shell under the cards: where strands are dense, a few mm under their lowest layer."""
    D, Q = _cube_sphere(n)
    # strand samples (direction, absolute offset above the inner surface), rising parts excluded
    pd, poff, ph = [], [], []
    for st in strands:
        if st.get('fly'):
            continue
        p = st['p']
        if len(p) < 4:
            continue
        cum = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
        keep = cum > 0.025
        pp = p[keep][::2]
        if len(pp) == 0:
            continue
        pd.append(_norm(pp - k.O))
        poff.append(np.linalg.norm(pp - k.O, axis=1))
        ph.append(np.full(len(pp), st['h']))
    pd = np.concatenate(pd)
    pr = np.concatenate(poff)
    lo_p, out_p = radii(k, pd)
    off = pr - lo_p                       # height above the inner surface (m)
    cosr = math.cos(math.radians(5.0))
    cnt = np.zeros(len(D))
    low = np.full(len(D), np.inf)
    for c0 in range(0, len(D), 512):
        dots = D[c0:c0 + 512] @ pd.T
        m = dots > cosr
        cnt[c0:c0 + 512] = m.sum(1)
        offm = np.where(m, off[None, :], np.inf)
        # 15th percentile-ish: the lowest dense layer (ignore a few stray low points)
        srt = np.sort(offm, axis=1)
        kidx = np.clip((m.sum(1) * 0.15).astype(int), 0, srt.shape[1] - 1)
        low[c0:c0 + 512] = srt[np.arange(len(kidx)), kidx]
    lo_d, out_d = radii(k, D)
    T = out_d - lo_d
    # region: the scalp inside the hairline (no bald crown) plus wherever the strands are dense
    Sd = k.O + D * lo_d[:, None]
    az, el = azel(k, Sd)
    hl = hairline_el(az)
    inside_region = (cnt >= 6) | (el >= hl + 2.0)
    # never on the forehead / face (in front, below the hairline)
    inside_region &= ~((el < hl + 1.0) & (np.abs(az) < 75))
    # deeper on top (where the camera's top silhouette grazes it, a cap close under the clumps
    # showed as dark notches between them)
    off_cap = np.where(np.isfinite(low), low - 0.003 - 0.004 * _ss(25.0, 45.0, el), 0.0)
    off_cap = np.clip(off_cap, 0.0015, np.maximum(0.0015, 0.55 * T))
    # the cap obeys the same photo rules as the strands (never over the visible ears / face)
    Pc = k.O + D * (lo_d + off_cap)[:, None]
    nD = len(D)
    inside_region &= region_ok(k, Pc, np.full(nD, 0.5), np.zeros(nD), np.zeros(nD, int))
    Pe = k.O + D * out_d[:, None]
    inside_region &= region_ok(k, Pe, np.full(nD, 0.5), np.zeros(nD), np.zeros(nD, int))
    # smooth the offset over the mesh (vertex neighbours via quads)
    nb = [[] for _ in range(len(D))]
    for q in Q:
        for a in range(4):
            nb[q[a]].extend([q[(a + 1) % 4], q[(a + 3) % 4]])
    nb = [np.unique(x) for x in nb]
    for _ in range(4):
        off_cap = np.array([min(off_cap[i], 0.5 * off_cap[i] + 0.5 * off_cap[nb[i]].mean()) if len(nb[i]) else off_cap[i]
                            for i in range(len(D))])
    # shrink the region by one ring so the cap edge stays under the cards
    reg = inside_region.copy()
    for _ in range(1):
        reg = np.array([reg[i] and all(reg[j] for j in nb[i]) for i in range(len(D))])
    keepq = np.array([all(reg[q]) for q in Q])
    Qk = Q[keepq]
    used = np.unique(Qk)
    remap = -np.ones(len(D), int)
    remap[used] = np.arange(len(used))
    Vc = k.O + D[used] * (lo_d[used] + off_cap[used])[:, None]
    Vc = _clamp_outside(k, Vc, margin=0.0016)
    Qr = remap[Qk]
    # consistent outward winding
    nq = np.cross(Vc[Qr[:, 1]] - Vc[Qr[:, 0]], Vc[Qr[:, 2]] - Vc[Qr[:, 0]])
    inward = np.sum(nq * (Vc[Qr].mean(1) - k.O), -1) < 0
    Qr[inward] = Qr[inward][:, ::-1]
    return Vc, [tuple(q) for q in Qr]


# ============================================================================ texture atlas
def make_textures(force=False):
    """textures/hair_basecolor.png (RGBA, alpha = strand coverage) + hair_normal.png."""
    p_col, p_nrm = C.tex_path(TEX_BASE), C.tex_path(TEX_NORMAL)
    if p_col.exists() and p_nrm.exists() and not force:
        return p_col, p_nrm
    H = W = ATLAS
    col = np.zeros((H, W, 3))
    alpha = np.zeros((H, W))
    height = np.zeros((H, W))
    rng = np.random.default_rng(SEED + 99)
    t = (np.arange(H) + 0.5) / H              # 0 = root (top row) .. 1 = tip (bottom row)
    for kind, vi, x0, w in atlas_layout():
        a, c, hgt = _paint_strip(kind, w, t, rng)
        alpha[:, x0:x0 + w] = a
        col[:, x0:x0 + w] = c
        height[:, x0:x0 + w] = hgt
    # the texture carries TONE_HEADROOM x the albedo; HairTone (a 0..1 vertex colour) carries
    # tone / TONE_HEADROOM, so clump tones above 1 survive
    lin = np.array(HAIR_ALBEDO)[None, None, :] * TONE_HEADROOM * col
    rgba = np.dstack([C.linear_to_srgb(lin), alpha])
    C.save_png(C.tex_path(TEX_BASE), rgba)          # straight (unassociated) alpha, as glTF reads it
    nrm = C.height_to_normal(C.gaussian_blur(height, 0.6), strength=2.5)
    C.save_image(TEX_NORMAL, nrm)
    return p_col, p_nrm


STRIP_CFG = {
    #          clumps, subs/clump, sub width px, clump spread px, clump end, sub taper, inset
    'dense':  (7, 8, (6.0, 10.0), (12.0, 18.0), (0.86, 1.00), (0.05, 0.12), 0.06),
    'medium': (8, 5, (3.5, 6.5), (8.0, 14.0), (0.76, 1.00), (0.05, 0.13), 0.09),
    'wispy':  (9, 4, (2.2, 4.2), (5.0, 10.0), (0.58, 1.00), (0.06, 0.15), 0.09),
    # flyaway strips: one strand filling ~40 % of the strip, so the 1 mm cards keep their alpha when
    # mip-mapped (a 4/64 strand broke into dashes under three.js alpha-test)
    'fine':   (1, 3, (10.0, 14.0), (8.0, 12.0), (0.88, 1.00), (0.05, 0.12), 0.30),
}


def _paint_strip(kind, w, t, rng):
    """One vertical strip (H, w): alpha, colour multiplier (~1), height (normal map).

    Clumps of sub-strands: each sub-strand ends at its own length with a short pointed taper,
    so the clump tips fray like real hair ends; bodies overlap ~2x so the dense strips keep a
    solid core when mip-mapped (three.js)."""
    H = len(t)
    X = np.arange(w) + 0.5
    ncl, nsub, swr, spr, cer, tpr, inset = STRIP_CFG[kind]
    alpha = np.zeros((H, w))
    col = np.full((H, w), 0.85)
    hgt = np.zeros((H, w))
    centres = np.linspace(w * inset, w * (1 - inset), ncl) + rng.uniform(-0.3, 0.3, ncl) * (w / ncl)
    if kind == 'fine':
        centres = rng.uniform(w * 0.45, w * 0.55, ncl)
    lf = C.value_noise((H, 8), 9.0, seed=int(rng.integers(1 << 30)), octaves=3)
    for ci, c0 in enumerate(centres):
        A = rng.uniform(0.8, 3.0) * (1.0 if kind != 'fine' else 1.5)
        f = rng.uniform(0.5, 2.0)
        ph = rng.uniform(0, 2 * np.pi)
        drift = rng.uniform(-0.06, 0.06) * w
        spread = rng.uniform(*spr)
        c_end = rng.uniform(*cer)
        cx = c0 + A * np.sin(2 * np.pi * f * t + ph) * (0.4 + t) + drift * t * t
        gather = 1.0 - 0.55 * _ss(c_end - 0.35, c_end, t)          # clump tips gather
        for j in range(nsub):
            o = rng.uniform(-1, 1)
            sw = rng.uniform(*swr)
            # most sub-strands run to the clump end, some stop earlier (layered, frayed ends)
            t_end = c_end - (rng.exponential(0.05) if rng.random() < 0.7 else rng.uniform(0.05, 0.45))
            t_end = float(np.clip(t_end, 0.25, 1.0))
            tap = rng.uniform(*tpr)
            a2, f2, p2 = rng.uniform(0.2, 1.0), rng.uniform(2.0, 6.0), rng.uniform(0, 2 * np.pi)
            xj = cx + o * 0.5 * spread * gather + a2 * np.sin(2 * np.pi * f2 * t + p2)
            start = rng.uniform(0.0, 0.035)
            half = 0.5 * sw * np.clip((t_end - t) / tap, 0, 1) ** 0.85 * _ss(start, start + 0.02, t)
            lo_c = int(max(0, np.floor(xj.min() - sw - 2)))
            hi_c = int(min(w, np.ceil(xj.max() + sw + 2)))
            if hi_c <= lo_c:
                continue
            d = np.abs(X[None, lo_c:hi_c] - xj[:, None])
            cov = np.clip(half[:, None] - d + 0.5, 0, 1) * np.clip(2.0 * half, 0, 1)[:, None]
            b = (0.55 + 1.05 * rng.random() ** 1.6) * (1 + 0.35 * (lf[:, (ci + j) % 8] - 0.5))[:, None]
            # inner shading across the sub-strand (slightly brighter centre line)
            core = np.clip(1 - (d / np.maximum(half[:, None], 0.4)) ** 2, 0, 1)
            shade = b * (0.85 + 0.25 * core)
            sl = (slice(None), slice(lo_c, hi_c))
            col[sl] = col[sl] * (1 - cov) + shade * cov
            alpha[sl] = np.maximum(alpha[sl], cov)
            hgt[sl] = np.maximum(hgt[sl], core * cov)
    # fine streaks inside the strands (sub-pixel hairs)
    n4 = rng.random(w * 4 + 64)
    n4 = (n4 - n4.min()) / (n4.max() - n4.min() + 1e-9)
    wave = 1.5 * np.sin(2 * np.pi * rng.uniform(0.5, 1.5) * t + rng.uniform(0, 6.3))
    xs = (X[None, :] - wave[:, None]) * 4 + 32
    streak = np.interp(xs.ravel(), np.arange(len(n4)), n4).reshape(H, w)
    val = col * (0.72 + 0.56 * streak)
    val *= (0.80 + 0.20 * _ss(0.0, 0.18, t))[:, None]          # roots darker
    val *= (1.0 + 0.08 * _ss(0.65, 1.0, t))[:, None]           # tips a touch lighter
    # transparent texels carry the average hair colour (no dark/bright halo when filtered)
    m = alpha > 0.02
    mean = float(val[m].mean()) if m.any() else 1.0
    val = np.where(m, val, mean)
    colr = np.repeat(val[..., None], 3, axis=2)
    hue = (np.interp(xs.ravel(), np.arange(len(n4)), np.roll(n4, 11)).reshape(H, w) - 0.5) * 0.08
    colr[..., 0] *= 1 + hue
    colr[..., 2] *= 1 - hue
    return alpha, colr, hgt + 0.15 * streak * (alpha > 0.5)


def push_out_of_head(k, V, faces, head, margin=0.0016, iters=3):
    """If KM_Head is already in the scene (build_character builds it first), keep every hair
    vertex and quad centre >= margin outside it. The head is posed; the hair is canonical, so the
    test runs on posed positions (as the integrator will place them)."""
    from mathutils.bvhtree import BVHTree
    dg = __import__('bpy').context.evaluated_depsgraph_get()
    bvh = BVHTree.FromObject(head, dg)
    Mh = np.array(head.matrix_world)
    Mi = np.linalg.inv(Mh)
    Q = np.array([list(f) for f in faces], int)
    moved = np.zeros(len(V), bool)

    def deficit(P):
        pl = P @ Mi[:3, :3].T + Mi[:3, 3]
        out = np.zeros((len(P), 3))
        for i, p in enumerate(pl):
            loc, nrm, _, dist = bvh.find_nearest(tuple(p), 0.02)
            if loc is None:
                continue
            nrm = np.array(nrm)
            sd = float(np.dot(p - np.array(loc), nrm))
            if sd < margin:
                out[i] = (Mh[:3, :3] @ nrm) * (margin - sd + 1e-4)
        return out
    for _ in range(iters):
        Pp = posed(k, V)
        dv = deficit(Pp)
        # quad centres that dip in (a twisted card over a convex spot) move their whole quad
        dc = deficit(Pp[Q].mean(1))
        bad = np.nonzero(np.linalg.norm(dc, axis=1) > 0)[0]
        for qi in bad:
            for vi in Q[qi]:
                if np.linalg.norm(dc[qi]) > np.linalg.norm(dv[vi]):
                    dv[vi] = dc[qi]
        hit = np.linalg.norm(dv, axis=1) > 0
        if not hit.any():
            break
        moved |= hit
        V = unposed(k, Pp + dv)
    return V, int(moved.sum())


def _bvh_world(obj):
    """BVH of an object's evaluated mesh in world coordinates."""
    import bpy
    from mathutils.bvhtree import BVHTree
    dg = bpy.context.evaluated_depsgraph_get()
    oe = obj.evaluated_get(dg)
    me = oe.to_mesh()
    M = np.asarray(obj.matrix_world)
    co = np.zeros(len(me.vertices) * 3)
    me.vertices.foreach_get('co', co)
    co = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
    me.calc_loop_triangles()
    tris = [tuple(t.vertices) for t in me.loop_triangles]
    oe.to_mesh_clear()
    return BVHTree.FromPolygons([tuple(v) for v in co], tris)


def clip_strands_to_surface(k, strands, bvh, clear, zmax, min_pts=6):
    """Cut each strand (posed positions, as the integrator places the hair) at its first point below
    zmax that comes within `clear` of the surface or whose segment crosses it. Strands left with
    fewer than min_pts points are dropped. Returns (strands, n_cut, n_dropped)."""
    from mathutils import Vector
    out, n_cut, n_drop = [], 0, 0
    for st in strands:
        if st.get('fly'):
            out.append(st)
            continue
        p = st['p']
        pp = posed(k, p)
        cut = None
        for i in np.nonzero(pp[:, 2] < zmax)[0]:
            loc, _, _, _ = bvh.find_nearest(Vector(pp[i]), clear)
            if loc is not None:
                cut = i
                break
            if i > 0:
                d = pp[i] - pp[i - 1]
                L = float(np.linalg.norm(d))
                if L > 1e-9 and bvh.ray_cast(Vector(pp[i - 1]), Vector(d / L), L)[0] is not None:
                    cut = i
                    break
        if cut is None:
            out.append(st)
            continue
        n_cut += 1
        if cut < min_pts:
            n_drop += 1
            continue
        st = dict(st, p=p[:cut], crisp=False)
        out.append(st)
    return out, n_cut, n_drop


def card_crossings(k, V, F, bvh):
    """Quads whose long edges (along the strand) pass through the surface (posed positions)."""
    from mathutils import Vector
    Vp = posed(k, V)
    bad = []
    for qi, (a0, a1, b0, b1) in enumerate(F):
        for p, q in ((a0, b1), (a1, b0)):
            d = Vp[q] - Vp[p]
            L = float(np.linalg.norm(d))
            if L > 1e-9 and bvh.ray_cast(Vector(Vp[p]), Vector(d / L), L)[0] is not None:
                bad.append(qi)
                break
    return np.array(bad, int)


def trim_crossing_strands(strands, quad_strand, bad_quads, seg_index, min_frac=0.25):
    """Shorten every strand whose card crosses the head (e.g. through the pinna) to end before its
    first crossing card segment; strands that would keep < min_frac of their length are dropped."""
    first = {}
    for qi in bad_quads:
        si = int(quad_strand[qi])
        first[si] = min(first.get(si, 1 << 30), int(seg_index[qi]))
    out = []
    for si, st in enumerate(strands):
        if si not in first:
            out.append(st)
            continue
        p = st['p']
        seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
        cum = np.concatenate([[0], np.cumsum(seg)])
        nseg = int(np.clip(round(cum[-1] / 0.0115), 3, 14)) if not st.get('fly') else int(np.clip(round(cum[-1] / 0.006), 4, 10))
        s_cut = cum[-1] * first[si] / nseg - 0.002
        if s_cut < min_frac * cum[-1] or s_cut <= 0.01:
            continue
        m = int(np.searchsorted(cum, s_cut))
        q = np.concatenate([p[:m], [np.array([np.interp(s_cut, cum, p[:, j]) for j in range(3)])]])
        out.append(dict(st, p=q, crisp=False))
    return out


def head_neck_weights(head):
    """KM_Head's per-vertex neck share (neck + chest groups) and posed world positions."""
    n = len(head.data.vertices)
    co = np.zeros(n * 3)
    head.data.vertices.foreach_get('co', co)
    co = co.reshape(-1, 3) @ np.asarray(head.matrix_world)[:3, :3].T + np.asarray(head.matrix_world)[:3, 3]
    gi = {g.index: g.name for g in head.vertex_groups}
    w = np.zeros(n)
    for v in head.data.vertices:
        for g in v.groups:
            if gi.get(g.group) in (C.BONE_NECK, C.BONE_CHEST):
                w[v.index] += g.weight
    return co, np.clip(w, 0.0, 1.0)


def neck_weights(k, V, head=None, vstrand=None):
    """Neck share (0..1, the rest goes to 'head') per hair vertex. With KM_Head in the scene each
    vertex copies the share of the nearest skin vertex (the hair over the nape and beside the neck
    then moves with the skin under it when the head turns, instead of sweeping through the hood);
    along each strand the share never decreases from root to tip. Without KM_Head: a fixed blend
    below the ears at the back."""
    az, _ = azel(k, V)
    w_fallback = 0.5 * _ss(1.600, 1.540, V[:, 2]) * _ss(80.0, 110.0, np.abs(az))
    if head is None:
        w = w_fallback
    else:
        from mathutils.kdtree import KDTree
        co, wh = head_neck_weights(head)
        kd = KDTree(len(co))
        for i, p in enumerate(co):
            kd.insert(p, i)
        kd.balance()
        Vp = posed(k, V)
        w = np.array([wh[kd.find(p)[1]] for p in Vp])
        w = np.where(V[:, 2] > 1.640, 0.0, w)          # the scalp (head) never takes neck share
    if vstrand is not None:                              # monotonic root -> tip along each strand
        order = np.arange(len(V))
        for s in np.unique(vstrand):
            ix = order[vstrand == s]
            w[ix] = np.maximum.accumulate(w[ix])
    return np.clip(w, 0.0, 1.0)


def tone_ramp(k, V):
    """HairTone's occlusion ramp by height, blended front -> side by azimuth."""
    az, _ = azel(k, V)
    ws = _ss(TONE_SIDE_AZ[0], TONE_SIDE_AZ[1], np.abs(az))
    return np.interp(V[:, 2], TONE_Z, TONE_FRONT) * (1 - ws) + np.interp(V[:, 2], TONE_Z, TONE_SIDE) * ws


# ============================================================================ build (Blender)
def build(collection=None):
    """Create KM_HairCap and KM_Hair in the current scene. Returns {name: object}.

    Uses what the scene already holds (build_character builds the head and the hoodie first):
    KM_Head -> the real pinnae for the ear rules, strands crossing the head trimmed, every vertex
    pushed >= 1.6 mm outside it, neck weights copied from its skin; KM_Hoodie -> strands stop
    HOOD_CLEAR before the hood. All tests use the posed positions (head.R_POSE)."""
    import bpy
    t0 = time.time()
    k = ctx()
    head = bpy.data.objects.get(C.OBJ_HEAD)
    head = head if head is not None and head.type == 'MESH' else None
    hood = bpy.data.objects.get(C.OBJ_HOODIE)
    hood = hood if hood is not None and hood.type == 'MESH' else None
    k.ear_geom = (_ear_geom_from_head(k, head) if head is not None else None) or _ear_geom_proxy(k)
    k.hood = hood.name if hood is not None else None
    make_textures(force=True)     # ~1 s, deterministic: keeps the atlas in sync with HAIR_ALBEDO
    strands = make_strands(k)
    stats = {}
    if hood is not None:
        strands, n_cut, n_drop = clip_strands_to_surface(k, strands, _bvh_world(hood), HOOD_CLEAR, zmax=1.62)
        stats['hood_clip'] = dict(cut=n_cut, dropped=n_drop)
    V, F, UV, NRM = build_cards(k, strands)
    if head is not None:
        bvh_head = _bvh_world(head)
        trims = []
        for _ in range(2):
            bad = card_crossings(k, V, F, bvh_head)
            if len(bad) == 0:
                break
            qs = build_cards.quad_strand
            # segment index of each quad within its strand
            first_q = np.concatenate([[0], np.nonzero(np.diff(qs))[0] + 1])
            start = np.zeros(len(qs), int)
            start[first_q] = first_q
            start = np.maximum.accumulate(start)
            seg_index = np.arange(len(qs)) - start
            n0 = len(strands)
            strands = trim_crossing_strands(strands, qs, bad, seg_index)
            trims.append(dict(crossing_quads=int(len(bad)), dropped=n0 - len(strands)))
            V, F, UV, NRM = build_cards(k, strands)
        stats['head_trim'] = trims
    Vc, Fc = build_cap(k, strands)
    n_pushed = 0
    if head is not None:
        V, n1 = push_out_of_head(k, V, F, head)
        Vc, n2 = push_out_of_head(k, Vc, Fc, head)
        n_pushed = n1 + n2
    mat_hair = C.pbr_material(C.MAT_HAIR, base_color_tex=TEX_BASE, alpha_clip=True, double_sided=True,
                              roughness=HAIR_ROUGHNESS, specular_level=HAIR_SPECULAR,
                              normal_tex=TEX_NORMAL, normal_strength=1.6, vertex_color='HairTone')
    cap_col = tuple(np.array(HAIR_ALBEDO) * CAP_ALBEDO_SCALE)
    # single-sided (outward winding, build_cap): from below, inside the side curtains, its flat untextured back
    # faces showed as dark slabs in front of the hair shell's (textured) inner side
    mat_cap = C.pbr_material(C.MAT_HAIR_CAP, base_color=cap_col, roughness=0.62, specular_level=CAP_SPECULAR,
                             double_sided=False)
    for m in (mat_hair, mat_cap):
        bsdf = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
        bsdf.inputs['Specular Tint'].default_value = (*HAIR_SPEC_TINT, 1.0)
    col = collection or bpy.context.scene.collection
    me = C.mesh_from_arrays(C.OBJ_HAIR, V, F, uvs=UV, materials=[mat_hair])
    me.normals_split_custom_set_from_vertices([tuple(n) for n in NRM])
    tone = tone_ramp(k, V) * build_cards.layer_shade / TONE_HEADROOM
    ca = me.color_attributes.new('HairTone', 'BYTE_COLOR', 'POINT')
    rgba = np.repeat(np.clip(tone, 0, 1)[:, None], 4, axis=1)
    rgba[:, 3] = 1.0
    ca.data.foreach_set('color', rgba.astype(np.float32).ravel())
    me.color_attributes.active_color = ca
    ob = C.object_from_mesh(C.OBJ_HAIR, me, col)
    mc = C.mesh_from_arrays(C.OBJ_HAIR_CAP, Vc, Fc, materials=[mat_cap])
    oc = C.object_from_mesh(C.OBJ_HAIR_CAP, mc, col)
    # skinning: 'head', plus a 'neck' share for the lowest hair (see neck_weights)
    wn_cards = neck_weights(k, V, head, build_cards.vert_strand)
    wn_cap = neck_weights(k, Vc, head)
    for o, wn in ((ob, wn_cards), (oc, wn_cap)):
        gh = o.vertex_groups.new(name=C.BONE_HEAD)
        gn = o.vertex_groups.new(name=C.BONE_NECK)
        for wv in np.unique(np.round(wn, 3)):
            ids = np.nonzero(np.round(wn, 3) == wv)[0].tolist()
            gh.add(ids, float(1.0 - wv), 'REPLACE')
            if wv > 0.0:
                gn.add(ids, float(wv), 'REPLACE')
    stats.update(cards=len(strands), card_tris=2 * len(F), cap_tris=2 * len(Fc),
                 pose_applied=getattr(head_pose_matrix, 'applied', None),
                 ears_from=k.ear_geom['source'], hood=k.hood,
                 pushed_out_of_KM_Head=(n_pushed if head is not None else 'no KM_Head in scene'),
                 neck_weighted_verts=int((wn_cards > 0.005).sum() + (wn_cap > 0.005).sum()),
                 card_verts=len(V), cap_verts=len(Vc), seconds=round(time.time() - t0, 1))
    build.stats = stats
    build.strands = strands
    return {C.OBJ_HAIR: ob, C.OBJ_HAIR_CAP: oc}


# ============================================================================ previews / metrics
def _preview_head(k):
    """Temporary skin-coloured proxy head (not part of the deliverable)."""
    import bpy
    skin = C.pbr_material('hairprev skin', base_color=tuple(C.srgb_to_linear(np.array([0.78, 0.52, 0.42]))),
                          roughness=0.55, specular_level=0.4)
    obs = []
    for name, c, a, R in k.ells:
        bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=1.0, location=tuple(c))
        o = bpy.context.active_object
        o.name = f'hairprev_{name}'
        o.scale = tuple(a)
        o.data.materials.append(skin)
        bpy.ops.object.shade_smooth()
        obs.append(o)
    return obs


def _apply_pose(objs, k):
    """Previews only: rotate objects about the eye midpoint by the head pose (as build_character)."""
    from mathutils import Matrix
    M = np.eye(4)
    M[:3, :3] = k.pose_M
    M[:3, 3] = k.em - k.pose_M @ k.em
    Mm = Matrix([list(r) for r in M])
    for o in objs:
        o.matrix_world = Mm @ o.matrix_world


def _render_rgba(path, cam, res=None, samples=24):
    import bpy
    C.cycles_settings(samples)
    C.render_to(path, cam, res)
    return C.read_image(path)


def metrics_front(render_rgba, k):
    """IoU vs masks/hair.png (visible-hair region) + spill onto skin + colour means."""
    A = render_rgba[..., 3] > 0.5
    M = k.hair_mask
    skin = C.read_mask('skin') > 0.5
    hood = (C.read_mask('hoodie') > 0.5) | (C.read_mask('tee') > 0.5)
    Y = np.mgrid[0:C.IMG_H, 0:C.IMG_W][0]
    region = ~(skin | hood) & (Y < 905)
    inter = (A & M & region).sum()
    union = ((A | M) & region).sum()
    iou = inter / max(union, 1)
    iou_all = (A & M).sum() / max((A | M).sum(), 1)
    fp = A & ~M & region
    fn = M & ~A
    spill = A & skin
    # colour: strict render alpha, eroded mask
    Me = _erode(M, 3)
    sel = (render_rgba[..., 3] > 0.99) & Me
    ph = C.photo()
    rmean = (render_rgba[..., :3][sel] * 255).mean(0)
    pmean = (ph[sel] * 255).mean(0)
    rmed = np.median(render_rgba[..., :3][sel] * 255, 0)
    pmed = np.median(ph[sel] * 255, 0)
    out = dict(iou_visible=round(float(iou), 4), iou_raw=round(float(iou_all), 4),
               false_pos_px=int(fp.sum()), false_neg_px=int(fn.sum()), spill_on_skin_px=int(spill.sum()),
               mask_px=int(M.sum()), colour_px=int(sel.sum()),
               render_mean_srgb=[round(float(x), 1) for x in rmean], photo_mean_srgb=[round(float(x), 1) for x in pmean],
               render_median_srgb=[round(float(x), 1) for x in rmed], photo_median_srgb=[round(float(x), 1) for x in pmed])
    # where it differs: per band
    bands = {}
    for nm, (y0, y1) in {'top<560': (0, 560), '560-700': (560, 700), '700-805': (700, 805), '805-905': (805, 905)}.items():
        b = (Y >= y0) & (Y < y1)
        bands[nm] = dict(fp=int((fp & b).sum()), fn=int((fn & b).sum()), spill=int((spill & b).sum()))
    out['bands'] = bands
    return out, fp, fn, spill


def _row_extents(mask, rows):
    lo, hi = [], []
    for v in rows:
        xs = np.nonzero(mask[int(v)])[0]
        lo.append(xs.min() if len(xs) else np.nan)
        hi.append(xs.max() if len(xs) else np.nan)
    return np.array(lo, float), np.array(hi, float)


def _composite(render_rgba, photo):
    a = render_rgba[..., 3:4]
    return render_rgba[..., :3] * a + photo * (1 - a)


def _robust_extents(m, v, win=9, need=6):
    row = m[int(v)].astype(float)
    kk = np.convolve(row, np.ones(win), mode='same')
    xs = np.nonzero((kk >= need) & (row > 0))[0]
    return (float(xs.min()), float(xs.max())) if len(xs) else (np.nan, np.nan)


def _replace_in_scene():
    """--in-scene: an assembled scene is open (kylemodel.blend: KM_Head, KM_Hoodie, ... already
    posed). Remove its hair, rebuild it here (the build then uses the real pinnae, head and hood),
    pose it like build_character.apply_head_pose and hold every other mesh out. Never saved."""
    import bpy
    global _CTX
    for nm in (C.OBJ_HAIR, C.OBJ_HAIR_CAP):
        o = bpy.data.objects.get(nm)
        if o is not None:
            me = o.data
            bpy.data.objects.remove(o, do_unlink=True)
            bpy.data.meshes.remove(me)
    for nm in (C.MAT_HAIR, C.MAT_HAIR_CAP):
        m = bpy.data.materials.get(nm)
        if m is not None:
            m.name = nm + ' (scene)'
    _CTX = None
    objs = build(bpy.data.collections.get('Kyle'))
    k = ctx()
    _apply_pose(list(objs.values()), k)
    others = [o for o in bpy.data.objects if o.type == 'MESH' and o.name not in objs and not o.name.startswith('KM preview')]
    for o in others:
        o.is_holdout = True
    return objs, k, others


def fit_silhouette(iters=3, gain=0.6, write=False, in_scene=False):
    """Refine FIT_ROWS against masks/hair.png (see the note at FIT_ROWS). in_scene: refit inside an
    opened assembled .blend (real head and hood as holdouts, as the integrator builds the hair)."""
    global FIT_ROWS, _CTX
    import bpy
    M = C.read_mask('hair') > 0.5
    for it in range(iters):
        if in_scene:
            objs, k, _ = _replace_in_scene()
        else:
            C.reset_scene()
            _CTX = None
            objs = build()
            k = ctx()
            head = _preview_head(k)
            _apply_pose(list(objs.values()) + head, k)
            for o in head:
                o.is_holdout = True
        C.setup_preview_world()
        cam = C.photo_camera()
        bpy.context.scene.render.resolution_percentage = 50
        rgba = _upsample(_render_rgba(PREVIEW / '_fit.png', cam, samples=16))
        m, _, _, _ = metrics_front(rgba, k)
        print(f'HAIR fit {it}: iou_visible {m["iou_visible"]}  fp {m["false_pos_px"]}  fn {m["false_neg_px"]}')
        A = rgba[..., 3] > 0.5
        tab = np.array(FIT_ROWS, float)
        vs = np.arange(462, 902, 4)
        cx = float(C.project(posed(k, k.O))[0][0, 0])
        sl = np.interp(vs, tab[:, 0], tab[:, 1])
        sr = np.interp(vs, tab[:, 0], tab[:, 2])
        for i, v in enumerate(vs):
            rl, rr = _robust_extents(A, v)
            ml, mr = _robust_extents(M, v)
            if np.isfinite(rl) and np.isfinite(ml) and cx - rl > 8:
                sl[i] *= 1 + gain * (np.clip((cx - ml) / (cx - rl), 0.85, 1.15) - 1)
            if np.isfinite(rr) and np.isfinite(mr) and rr - cx > 8:
                sr[i] *= 1 + gain * (np.clip((mr - cx) / (rr - cx), 0.85, 1.15) - 1)
        ker = np.exp(-0.5 * (np.arange(-6, 7) * 4 / 8.0) ** 2)
        ker /= ker.sum()
        sl = np.convolve(np.pad(sl, 6, mode='edge'), ker, mode='valid')
        sr = np.convolve(np.pad(sr, 6, mode='edge'), ker, mode='valid')
        vv = np.arange(462, 902, 8)
        rows = [(440.0, float(np.interp(462, vs, sl)), float(np.interp(462, vs, sr)))]
        rows += [(float(v), float(np.interp(v, vs, sl)), float(np.interp(v, vs, sr))) for v in vv]
        rows += [(960.0, rows[-1][1], rows[-1][2])]
        FIT_ROWS = rows
    (PREVIEW / '_fit.png').unlink(missing_ok=True)
    body = '# FIT_ROWS_BEGIN\nFIT_ROWS = [  # (v_px, scale_left, scale_right)\n'
    body += ''.join(f'    ({v:.0f}, {a:.4f}, {b:.4f}),\n' for v, a, b in FIT_ROWS) + ']\n'
    if write:
        src = Path(__file__).read_text()
        i0, i1 = src.index('# FIT_ROWS_BEGIN'), src.index('# FIT_ROWS_END')
        Path(__file__).write_text(src[:i0] + body + src[i1:])
        print('HAIR fit: FIT_ROWS written to', __file__)
    else:
        print(body)


def main(argv):
    import bpy
    quick = '--quick' in argv
    views = '--views' in argv
    PREVIEW.mkdir(parents=True, exist_ok=True)
    in_scene = '--in-scene' in argv and bpy.data.objects.get(C.OBJ_HEAD) is not None
    if '--fit' in argv:
        n = int(argv[argv.index('--fit') + 1])
        fit_silhouette(n, write='--fit-write' in argv, in_scene=in_scene)
        return
    t0 = time.time()
    if in_scene:                  # Blender -b kylemodel.blend --python hair.py -- --in-scene
        objs, k, head = _replace_in_scene()
    else:
        C.reset_scene()
        objs = build()
        k = ctx()
    st = build.stats
    print('HAIR build', json.dumps(st))
    ob, oc = objs[C.OBJ_HAIR], objs[C.OBJ_HAIR_CAP]
    if '--albedo0' in argv:       # specular floor: what the lighting gives with a black albedo
        for mat in (bpy.data.materials[C.MAT_HAIR], bpy.data.materials[C.MAT_HAIR_CAP]):
            bsdf = next(n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
            for lk in list(bsdf.inputs['Base Color'].links):
                mat.node_tree.links.remove(lk)
            bsdf.inputs['Base Color'].default_value = (0.0, 0.0, 0.0, 1.0)
    if not in_scene:
        head = _preview_head(k)
        _apply_pose([ob, oc] + head, k)
    C.setup_preview_world()
    cam = C.photo_camera()
    scene = bpy.context.scene
    pct = 50 if quick else 100
    # 1) front, hair only with the proxy head as holdout -> metrics
    for o in head:
        o.is_holdout = True
    scene.render.resolution_percentage = pct
    rgba = _render_rgba(PREVIEW / 'front_hair.png', cam, samples=16 if quick else 48)
    if pct != 100:
        rgba = _upsample(rgba)
    m, fp, fn, spill = metrics_front(rgba, k)
    m['build'] = st
    ph = C.photo()
    comp = _composite(rgba, ph)
    C.save_png(PREVIEW / 'front_composite.png', comp)
    diff = ph * 0.35
    both = (rgba[..., 3] > 0.5) & k.hair_mask
    diff[both] = diff[both] * 0.4 + np.array([0.2, 0.7, 0.2]) * 0.6
    diff[fp] = (1.0, 0.15, 0.1)
    diff[fn] = (0.1, 0.4, 1.0)
    diff[spill] = (1.0, 0.9, 0.1)
    C.save_png(PREVIEW / 'front_diff.png', diff)
    # row extents for the fit
    rows = np.arange(462, 900, 4)
    A = rgba[..., 3] > 0.5
    hm = k.hair_mask
    rl, rr = _row_extents(A, rows)
    ml, mr = _row_extents(hm, rows)
    m['rows'] = dict(v=rows.tolist(), render_l=rl.tolist(), render_r=rr.tolist(), mask_l=ml.tolist(), mask_r=mr.tolist())
    (PREVIEW / 'metrics.json').write_text(json.dumps(m, indent=1))
    print('HAIR metrics', json.dumps({kk: v for kk, v in m.items() if kk != 'rows'}))
    if views:
        for o in head:
            o.is_holdout = False
        c0 = k.O + np.array([0.0, 0.0, 0.0])
        res = (560, 640) if quick else (840, 960)
        for nm, az in (('q34_left', -35.0), ('q34_right', 35.0), ('profile_left', -90.0), ('profile_right', 90.0),
                       ('back', 180.0), ('front', 0.0), ('crown', 160.0)):
            a = math.radians(az)
            dist = 1.05
            up = 0.75 if nm == 'crown' else 0.06
            loc = c0 + np.array([dist * math.sin(a), -dist * math.cos(a), up])
            camv = C.look_camera(f'hairprev cam {nm}', loc, c0 + np.array([0, 0, -0.01]), lens=85.0)
            scene.render.film_transparent = False
            C.cycles_settings(16 if quick else 48, transparent=False)
            C.render_to(PREVIEW / f'view_{nm}.png', camv, res)
        # cap containment: cap-only vs cards-only silhouettes from five views
        cont = {}
        for o in head:
            o.hide_render = True
        for nm, az in (('front', 0.0), ('q34_left', -35.0), ('profile_left', -90.0), ('profile_right', 90.0), ('back', 180.0)):
            a = math.radians(az)
            loc = c0 + np.array([1.05 * math.sin(a), -1.05 * math.cos(a), 0.06])
            camv = C.look_camera(f'hairprev cam {nm}', loc, c0 + np.array([0, 0, -0.01]), lens=85.0)
            C.cycles_settings(8, transparent=True)
            ob.hide_render, oc.hide_render = True, False
            capm = C.read_image(C.render_to(PREVIEW / f'_cap_{nm}.png', camv, (420, 480)))[..., 3] > 0.5
            ob.hide_render, oc.hide_render = False, True
            cardm = C.read_image(C.render_to(PREVIEW / f'_cards_{nm}.png', camv, (420, 480)))[..., 3] > 0.5
            outside = capm & ~_dilate(cardm, 2)
            cont[nm] = int(outside.sum())
            vis = np.zeros(capm.shape + (3,))
            vis[cardm] = (0.45, 0.45, 0.45)
            vis[capm & cardm] = (0.25, 0.35, 0.55)
            vis[outside] = (1.0, 0.1, 0.1)
            C.save_png(PREVIEW / f'cap_check_{nm}.png', vis)
            (PREVIEW / f'_cap_{nm}.png').unlink()
            (PREVIEW / f'_cards_{nm}.png').unlink()
        ob.hide_render = oc.hide_render = False
        m['cap_outside_cards_px'] = cont
        (PREVIEW / 'metrics.json').write_text(json.dumps(m, indent=1))
        print('HAIR cap containment', cont)
    print(f'HAIR done in {time.time() - t0:.1f}s')


def _upsample(img):
    """2x nearest upsample to the photo size (quick renders at 50%)."""
    up = np.repeat(np.repeat(img, 2, axis=0), 2, axis=1)
    return up[:C.IMG_H, :C.IMG_W]


if __name__ == '__main__':
    main(sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else [])
