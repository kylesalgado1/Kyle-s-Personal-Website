"""Bake KM_Head's skin texture from the photo (textures/head_basecolor.png, 2048x2048) and its
occlusion / roughness map (textures/head_orm.png).

For every texel of the head's UV map:
1. its 3D point and normal are found by rasterising the mesh in UV space (and where the blink morphs carry
   it when the lids close);
2. it is projected through the photo camera; it takes the photo's colour where the point
   faces the camera, is not hidden (z-buffer of the head from the camera), and the photo
   shows skin there (masks/skin.png, eroded, with a soft guard band against hair so no
   hair/background bleeds in; inside the traced brows, landmarks brow_R / brow_L, the polygon
   decides instead: the brows continue under the fringe tips). At the hair/skin junction (within
   JUNCTION_PX of the hair mask's edge: the part and fringe tips, the temples, the canthus, the cheek
   beside the side hair) it takes the photo itself, skin and wisps: the hair shell's alpha test cuts its
   thin matte there and the head shows through;
3. the photo's lighting is divided out. The photo holds Kyle's own sheen, and three.js adds the
   sky's sheen on top (image-based specular), so first that sheen - as three.js computes it for the
   texel's normal, view, roughness and specular occlusion (skin_sheen) - is subtracted; then the
   environment's own sky light (as the viewer builds it: sky equirect x light gain, straw ground
   below) gives the irradiance E(N) (order-2 spherical harmonics) and albedo = rest / (E (1 - T)).
   Rendering that albedo in the browser reproduces the photo instead of shading it twice;
4. at the face's periphery, deep shadow, hair strands over the skin and grazing views are left
   to the fill (not in the brows, the lids and the parting, where dark is the feature); the
   photo's own glints are kept in part and its fine detail is restored (mild unsharp mask: the
   photo is resampled twice on its way to the screen and the environment's lens softens it);
5. the upper lids' band that the blink stretches over the closed eye (the pretarsal skin between the lash line and the
   crease: the blink stops just below the photo's crease line, head.blink_offsets, so the crease itself stays put at
   full contrast; the band is UV-mapped by its closed shape, head.lid_uv_shift) takes the lid skin's colour with the
   photo's pretarsal tone kept smooth (lid_band: the photo's detail would streak over the 5-10x stretched lid); the
   eyes' corners keep the photo even where the masks drop it (photo_zones 'canthi'); the nose's flanks,
   seen obliquely, get less red (nose_chroma, NOSE_SPEC); toward the face's side edge the photo's
   shading moves from the albedo into the occlusion map (side_shading, side_continuation), so the
   fill meets it without a step in profile;
6. everything the photo does not show (forehead under the fringe, sides and back of the
   head and neck, ears under the hair) is filled by push-pull diffusion from squarely seen skin
   plus fine skin grain, the photo fading into it at its outer edge; the scalp above the hairline
   (and the temples down to the ear tops, under the hair) is tinted to dark, matte hair roots;
7. the lid-margin strips (inside the eye openings in UV) get a wet pink lid-margin colour;
8. occlusion (glTF occlusion map, head_orm.png R; three.js applies it to the sky's diffuse light
   AND its sheen): unseen skin takes the Cycles AO in full, ramped in from the photo's edge; photo
   texels keep it as specular occlusion only (their albedo is divided by it, so the diffuse is
   unchanged; less sheen on the lips and dark features); where the photo shows skin in shadow that
   the fill took over (neck under the hood rim, jaw and face sides under the hair), that shadow
   goes into the map.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

TEX = 2048
OUT_NAME = 'head_basecolor.png'
SKIN_ERODE = 2            # px of the photo skin mask dropped at its border
GUARD_FADE = (2.5, 5.5)   # photo px from hair: no photo at the near end, full at the far end (was a hard 4 px)
EDGE_FADE = (0.5, 2.5)    # photo px from the (eroded) skin mask's edge, same idea
PART_GUARD = (0.5, 1.5)   # the parting and the brows keep the photo up to ~1 px from the hair
JUNCTION_PX = (4.5, 6.0)  # photo px from the hair mask's edge (either side): the head takes the photo itself there
SEAM_MM = 30.0            # mm inside the photo's side edge over which its shading moves into the occlusion map
SEAM_RHO_MIN = 0.3        # ... at most this dark (relative to the face's clean skin)
SEAM_CHROMA = 0.6         # ... and this share of the clean skin's chroma at the edge (oblique, shaded skin delits too red)
SEAM_SMOOTH_MM = 7.0      # the side shading's reference skin and its continuation into the fill: extended by a normalised
                          # Gaussian (this sigma), not push_pull, whose coarse levels left 13-50 mm rectangles in the
                          # occlusion map on the cheeks' sides (light patches and vertical steps from +-30 to +-90 deg)
SIDE_AZ = (28.0, 50.0)    # deg from the front: the face's sides (side_shading, side_continuation) fade in over this ...
SIDE_Y = (-132.0, -100.0, 10.0, 45.0)   # ... and between these heights (mm; in over the first two, out over the
                          # last two: long ramps, the old 12-15 mm ones framed the cheek in a soft-edged rectangle)
SIDE_CAM_FACING = (0.15, 0.35)   # facing: the side continuation leaves texels the photo camera sees at least this squarely
                          # (the photo framing keeps its look); the old 0.02-0.12 left a strip of fill seen at grazing
                          # angles with the fill's lighter shading behind the cheek's photo shading (a light patch and a
                          # vertical step on the cheek from +-30 deg)
SHADOW_GRAZE = (0.05, 0.16)   # facing (n.v): the photo's shadow (Sb, Rb) on texels seen more obliquely than this is
                          # smoothed over SEAM_SMOOTH_MM: a photo row spans mm of skin there (bands in profile)
CONT_ALL = True           # side_continuation over the whole head (not the ears), not only the SIDE_AZ x SIDE_Y region:
                          # where that region (and its holes at the hair junction) ended, the fill's occlusion stepped from
                          # the continued photo shading to the bare AO ramp (a light rectangle under the hair on the
                          # cheek, dark blocks and horizontal bands from +-30 to +-90 deg)
CONT_FAR_MM = 4.0         # ... and the far field it turns into (the AO; the neck's shade below the jaw) smoothed this much
                          # (mm, normalised over the head's texels): the solid hair cards' AO patterns read as blotches
DETAIL_SIGMA_MM = 1.6     # skin detail for the fill (skin_detail): the photo albedo's log-detail finer than this ...
DETAIL_PATCH_MM = 13.3    # ... copied from the cheeks in random patches of this size (raised-cosine windows overlapping
                          # by half; 64 texels: the cylinder's 2048 wrap in whole steps)
DETAIL_CHEEK_PX = 46.0    # ... the source: plain cheek skin within this of each cheek's centre (photo px), seen squarely
DETAIL_KEEP = 1.0         # ... at this share of the cheeks' contrast. Without it the fill was a smooth block behind a
                          # vertical seam where the photo's skin texture ended (the jaw and the face's sides, +-30..90 deg)
GRAIN_KEEP = 0.5          # share of the old value-noise grain kept on top of it
EAR_FILL_REF = (1.0, 0.96, 0.96)   # the ears' unseen skin (the backs, the upper pinna): that side's cheek skin (seen
                          # squarely, its shading moved out) x this, faded in over EAR_FILL_PX texels from the ear's photo
                          # texels. The push-pull fill took the back of Kyle's left ear from the band's coarse levels: a
                          # pastel pink (sRGB ~224/139/143) that showed as a pink line along its rim from +90 to +130 deg
EAR_FILL_PX = 14.0
NOSE_OBLIQUE = (0.45, 0.85)  # facing (n.v): below this the photo saw the nose too obliquely for its colour
NOSE_RG_MAX = 1.0         # the oblique nose's albedo R/G at most this x the frontal nose's (0: off) ...
NOSE_CHEEK_MAX = 1.2      # ... and this x the cheeks'
NOSE_SPEC = 0.4           # share of the sky sheen on the nose (SPEC_PHOTO elsewhere); below ~0.35 the map's floor
                          # (0.3) would add sheen the delighting did not take out
FACING_LO, FACING_HI = 0.10, 0.40
GRAZE = (0.22, 0.55)      # periphery (jaw, neck, temples): no photo seen at grazing incidence (n.v)
GRAZE_NECK = 0.08         # ... a little stricter on the neck below the jaw
DELIGHT = 1.0             # 1 = divide out the full environment irradiance
GLINT_KEEP = 0.5          # share of the photo's specular glints kept in the albedo (nose tip, forehead)
SHARPEN = 1.2             # unsharp mask on the photo's luminance (photo px sigma SHARPEN_SIGMA)
SHARPEN_SIGMA = 1.0
# the upper lids' moving band (lid_band): the blink morph stretches the skin between the lash line and ~4 mm
# above it over the closed eye
LID_STRETCH = (1.25, 2.0)  # largest closed/open stretch of a lid texel: from here to there it takes the lid skin's colour
LID_GRAIN = 0.15          # skin grain amplitude on that lid skin (value noise, closed-lid photo space)
LID_E_MIX = 0.5           # lid skin albedo for the irradiance E_open^(1-x) E_closed^x
# share of the photo crease's contrast kept on the moving band, per eye. Round 3: the blink stops LID_CREASE_GAP_MM
# below the crease (head.blink_offsets), so the crease no longer moves and keeps its full contrast (round 2 kept 0.15
# on Kyle's right lid, whose crease the old 1 -> 4 mm falloff dragged over the closed lid)
LID_CREASE_KEEP = {'eye_R': 1.0, 'eye_L': 1.0}
LID_CREASE_SIGMA = 1.0    # px, the crease row's half width (gaussian sigma)
LID_SEED_PX = (2.0, 12.0)  # photo px above the crease line: the lid skin that seeds the band's colour (lid_band)
LID_TONE_SIGMA = 3.0      # texels: the band keeps the photo's darkening as a tone smoothed this much (lid_band)
CREASE_DIP = 0.02         # crease_rows: a column's dark line must dip this far below its neighbours (linear luminance)
CREASE_SMOOTH_PX = 2.5    # ... offsets smoothed along the lid with this gaussian sigma (px)
CREASE_DEV_PX = 2.5       # ... and kept within this of the median offset
LID_LASH_KEEP = 0.9       # share of the lash line's shadow kept just above the margin
LID_LASH_PX = 5.5         # photo px above the margin where the lash line's shadow ends
LID_BAND_KEEP = 0.1       # share of the photo's (smoothed) darkening kept on the whole moving band
CREASE_GAIN = {'eye_R': 1.0, 'eye_L': 1.4}   # the crease line's darkening (vs the lid skin above) to this power
MARGIN_OUTER_SRGB = (0.20, 0.11, 0.11)   # the lid margins' outer corner (the medial one keeps the pink caruncle)
CANTHUS_ZONE_PX = (9.0, 4.0, 0.0)  # photo px: the outer / inner canthus discs that keep the photo (photo_zones), and
                                   # how far the outer disc's centre sits beyond the outer canthus
LID_SPEC = {'eye_R': 0.92, 'eye_L': 0.8}   # share of the sky sheen on the lid band, per eye (closing, it faces the
                          # bright zenith; the map's floor is 0.3): the band vs the lid skin above, R/G within ~0.05 at
                          # w 0.25-1 (the eyes face the sky light differently)
LID_ROUGH = 0.68          # roughness of the lid band
SCALP_ROOT_SRGB = (0.13, 0.105, 0.11)
SCALP_SHEEN_CUT = 0.85    # share of the sky sheen cut on the scalp tint (roots under the hair are matte)
ROUGH_SKIN, ROUGH_LIPS, ROUGH_NECK_ADD, ROUGH_SCALP = 0.56, 0.60, 0.16, 0.80
ROUGH_SIDES, ROUGH_BROWS = 0.70, 0.75   # temples / jaw sides (vellus hair, stubble) and the brows: matte
ROUGH_JAW = 0.85          # the jaw's crease and underside (stubble): matte. At the skin's roughness the crease turned the
                          # sky's bright horizon into a thin highlight along the jaw, a hard light line (+6.5 levels)
                          # under the photo's soft jaw shadow
JAW_ROUGH_NY = (-0.10, -0.40)   # ... where the surface turns down (canonical normal y), ...
JAW_ROUGH_Y = (-140.0, -128.0, -95.0, -82.0)   # ... between these heights (mm; in over the first two, out over the last)
JAW_ROUGH_REL = (0.70, 0.80)   # ... where the photo shows the jaw's shadow (its luminance relative to the face's below the
                          # first value; none above the second: the lit neck below the jaw keeps the skin's sheen,
                          # which the photo shows there; hidden texels take it in full)
NOSE_ROUGH_DROP = 0.03    # T-zone sheen: the photo's own highlight now stays in the albedo
AO_STRENGTH = 0.6         # hair cards bake as solid occluders; real strands let light through
AO_SPEC_PHOTO = 0.85      # photo texels: AO strength on the sky sheen only (their diffuse is compensated)
SPEC_PHOTO = 1.0          # photo texels: share of the sky sheen kept (taken out of the photo before delighting)
SPEC_LIPS, SPEC_DARK = 0.55, 0.3    # ... less on the lips (frosted otherwise) and on dark features (brows, lash
                                    # lines, nostrils: greyed otherwise, worst when a blink turns the lid)
FILL_AO_RAMP = 25.0       # texels: occlusion of unseen skin ramps in from the photo's edge
EDGE_FEATHER = 12.0       # texels: the photo fades into the fill at its outer edge (hairline, jaw and neck sides)
LW = np.array([0.2126, 0.7152, 0.0722])
SKIN_SPECULAR = 0.84      # the Skin material's KHR_materials_specular factor (build_character: specular_level 0.42)
SHEEN_SCALE = 0.96        # sheen model vs browser captures with / without the skin's specular (fit 0.955-0.969)
SHEEN_ROUGHS = (0.35, 0.45, 0.55, 0.65, 0.75, 0.85)


# ----------------------------------------------------------------------------- raster
def rasterize(uv_tri, attrs, size):
    """uv_tri (T, 3, 2) in pixel units (x right, y down), attrs list of (T, 3, K).
    Returns covered mask (size, size) and interpolated attrs (size, size, K) each."""
    H = W = size
    out = [np.zeros((H, W, a.shape[2]), np.float64) for a in attrs]
    tid = np.full((H, W), -1, np.int64)
    x0 = np.clip(np.floor(uv_tri[:, :, 0].min(1)).astype(int), 0, W - 1)
    x1 = np.clip(np.ceil(uv_tri[:, :, 0].max(1)).astype(int), 0, W - 1)
    y0 = np.clip(np.floor(uv_tri[:, :, 1].min(1)).astype(int), 0, H - 1)
    y1 = np.clip(np.ceil(uv_tri[:, :, 1].max(1)).astype(int), 0, H - 1)
    for t in range(len(uv_tri)):
        if x1[t] < x0[t] or y1[t] < y0[t]:
            continue
        xs = np.arange(x0[t], x1[t] + 1) + 0.5
        ys = np.arange(y0[t], y1[t] + 1) + 0.5
        X, Y = np.meshgrid(xs, ys)
        a, b, c = uv_tri[t]
        den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(den) < 1e-12:
            continue
        l0 = ((b[1] - c[1]) * (X - c[0]) + (c[0] - b[0]) * (Y - c[1])) / den
        l1 = ((c[1] - a[1]) * (X - c[0]) + (a[0] - c[0]) * (Y - c[1])) / den
        l2 = 1 - l0 - l1
        m = (l0 >= -1e-4) & (l1 >= -1e-4) & (l2 >= -1e-4)
        if not m.any():
            continue
        yy = (Y[m] - 0.5).astype(int)
        xx = (X[m] - 0.5).astype(int)
        tid[yy, xx] = t
        for o, at in zip(out, attrs):
            o[yy, xx] = l0[m][:, None] * at[t, 0] + l1[m][:, None] * at[t, 1] + l2[m][:, None] * at[t, 2]
    return tid >= 0, out, tid


def zbuffer(px_tri, depth_tri, w, h):
    """Nearest depth per photo pixel for projected triangles (px_tri (T,3,2), depth (T,3))."""
    zb = np.full((h, w), np.inf)
    x0 = np.clip(np.floor(px_tri[:, :, 0].min(1)).astype(int), 0, w - 1)
    x1 = np.clip(np.ceil(px_tri[:, :, 0].max(1)).astype(int), 0, w - 1)
    y0 = np.clip(np.floor(px_tri[:, :, 1].min(1)).astype(int), 0, h - 1)
    y1 = np.clip(np.ceil(px_tri[:, :, 1].max(1)).astype(int), 0, h - 1)
    for t in range(len(px_tri)):
        if x1[t] < x0[t] or y1[t] < y0[t] or (x1[t] - x0[t]) * (y1[t] - y0[t]) > 4000:
            continue
        xs = np.arange(x0[t], x1[t] + 1) + 0.5
        ys = np.arange(y0[t], y1[t] + 1) + 0.5
        X, Y = np.meshgrid(xs, ys)
        a, b, c = px_tri[t]
        den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(den) < 1e-12:
            continue
        l0 = ((b[1] - c[1]) * (X - c[0]) + (c[0] - b[0]) * (Y - c[1])) / den
        l1 = ((c[1] - a[1]) * (X - c[0]) + (a[0] - c[0]) * (Y - c[1])) / den
        l2 = 1 - l0 - l1
        m = (l0 >= -1e-3) & (l1 >= -1e-3) & (l2 >= -1e-3)
        if not m.any():
            continue
        d = l0 * depth_tri[t, 0] + l1 * depth_tri[t, 1] + l2 * depth_tri[t, 2]
        yy = (Y[m] - 0.5).astype(int)
        xx = (X[m] - 0.5).astype(int)
        np.minimum.at(zb, (yy, xx), d[m])
    return zb


# ----------------------------------------------------------------------------- lighting
def sh9(n):
    x, y, z = n[..., 0], n[..., 1], n[..., 2]
    return np.stack([0.282095 * np.ones_like(x), 0.488603 * y, 0.488603 * z, 0.488603 * x,
                     1.092548 * x * y, 1.092548 * y * z, 0.315392 * (3 * z * z - 1), 1.092548 * x * z,
                     0.546274 * (x * x - y * y)], -1)


def env_radiance():
    """The environment light as the viewer builds it, in the character/world frame (Blender Z-up):
    sky = env_sky_light_equirect x light gain (upper hemisphere), ground = the straw disc's radiance
    (lower hemisphere). Returns directions (h, w, 3), linear radiance (h, w, 3), solid angles (h, w)."""
    img = C.read_image(C.tex_path('env_sky_light_equirect.png'))[..., :3]
    lin = C.srgb_to_linear(img) * np.array(C.ENV_LIGHT_GAIN)
    h, w, _ = lin.shape
    # Blender equirect: u = (pi - atan2(dy, dx)) / 2pi, v = 0.5 + el/pi (row 0 = zenith)
    v = 1.0 - (np.arange(h) + 0.5) / h
    u = (np.arange(w) + 0.5) / w
    U, Vv = np.meshgrid(u, v)
    phi = math.pi - U * 2 * math.pi
    el = (Vv - 0.5) * math.pi
    d = np.stack([np.cos(el) * np.cos(phi), np.cos(el) * np.sin(phi), np.sin(el)], -1)
    ground = C.srgb_to_linear(np.array([0.30, 0.23, 0.18]))
    L = np.where((d[..., 2] < 0)[..., None], ground[None, None, :], lin)
    dw = (2 * math.pi / w) * (math.pi / h) * np.cos(el)
    return d, L, dw


def environment_irradiance_sh():
    """SH9 of the irradiance (cosine-convolved radiance) of the environment light (env_radiance)."""
    d, L, dw = env_radiance()
    Y = sh9(d)                                      # (h, w, 9)
    coef = np.einsum('hwk,hwc,hw->kc', Y, L, dw)    # radiance SH (9, 3)
    A = np.array([math.pi, 2 * math.pi / 3, 2 * math.pi / 3, 2 * math.pi / 3, math.pi / 4, math.pi / 4, math.pi / 4, math.pi / 4, math.pi / 4])
    return coef * A[:, None] / math.pi              # irradiance / pi  (so albedo * E = outgoing radiance)


def prefiltered_env(roughs, res=(48, 96), step=8):
    """GGX-prefiltered radiance of the environment light (split sum, n = v = R) on a coarse equirect of
    reflection directions, one (h, w, 3) map per roughness: what three.js's PMREM holds."""
    d, L, dw = env_radiance()
    h0, w0 = d.shape[:2]
    # box-downsample the source (radiance-weighted by solid angle)
    hs, ws = h0 // step, w0 // step
    dws = dw[:hs * step, :ws * step].reshape(hs, step, ws, step).sum((1, 3))
    Ls = (L[:hs * step, :ws * step] * dw[:hs * step, :ws * step, None]).reshape(hs, step, ws, step, 3).sum((1, 3)) / np.maximum(dws, 1e-12)[..., None]
    ds = d[:hs * step, :ws * step].reshape(hs, step, ws, step, 3).mean((1, 3))
    ds /= np.linalg.norm(ds, axis=-1, keepdims=True)
    src_d, src_L, src_w = ds.reshape(-1, 3), Ls.reshape(-1, 3), dws.reshape(-1)
    th, tw = res
    v = 1.0 - (np.arange(th) + 0.5) / th
    u = (np.arange(tw) + 0.5) / tw
    U, Vv = np.meshgrid(u, v)
    phi = math.pi - U * 2 * math.pi
    el = (Vv - 0.5) * math.pi
    R = np.stack([np.cos(el) * np.cos(phi), np.cos(el) * np.sin(phi), np.sin(el)], -1).reshape(-1, 3)
    out = [np.zeros((len(R), 3)) for _ in roughs]
    for c0 in range(0, len(R), 512):                           # in chunks: (targets x sources) arrays
        nl = np.clip(R[c0:c0 + 512] @ src_d.T, -1.0, 1.0)
        nh2 = np.clip((1.0 + nl) * 0.5, 1e-6, 1.0)             # (R.h)^2 with h = normalize(R + l)
        base = np.clip(nl, 0.0, None) / (4.0 * np.sqrt(nh2)) * src_w[None, :]
        for o, r in zip(out, roughs):
            a2 = max(r, 0.05) ** 4                             # alpha = roughness^2
            wgt = base * (a2 / (math.pi * (nh2 * (a2 - 1.0) + 1.0) ** 2))
            o[c0:c0 + 512] = (wgt @ src_L) / np.maximum(wgt.sum(1), 1e-12)[:, None]
    return [o.reshape(th, tw, 3) for o in out]


def _lookup_dir(maps, dirs):
    """Bilinear lookup of equirect maps (Blender convention, as env_radiance) by unit directions (n, 3)."""
    th, tw = maps.shape[:2]
    phi = np.arctan2(dirs[:, 1], dirs[:, 0])
    el = np.arcsin(np.clip(dirs[:, 2], -1.0, 1.0))
    u = ((math.pi - phi) / (2 * math.pi)) % 1.0
    v = 0.5 + el / math.pi
    x = u * tw - 0.5
    y = (1.0 - v) * th - 0.5
    x0 = np.floor(x).astype(int); y0 = np.clip(np.floor(y).astype(int), 0, th - 2)
    fx = (x - x0)[:, None]; fy = np.clip(y - y0, 0.0, 1.0)[:, None]
    x0 %= tw; x1 = (x0 + 1) % tw
    a = maps[y0, x0] * (1 - fx) + maps[y0, x1] * fx
    b = maps[y0 + 1, x0] * (1 - fx) + maps[y0 + 1, x1] * fx
    return a * (1 - fy) + b * fy


def skin_sheen(N, V, rough, E, pref, roughs):
    """The sky sheen three.js adds to the skin (MeshPhysicalMaterial image-based specular: single and
    multiple scattering, before specular occlusion), per texel (n, 3), and the share of light it takes
    from the diffuse (n,). N, V unit normals and view vectors, rough per texel, E the diffuse irradiance / pi."""
    dotNV = np.clip(np.sum(N * V, 1), 0.0, 1.0)
    R = -V + 2.0 * dotNV[:, None] * N
    R = R + (N - R) * (rough ** 2)[:, None]
    R /= np.maximum(np.linalg.norm(R, axis=1, keepdims=True), 1e-9)
    ri = np.clip(np.interp(rough, roughs, np.arange(len(roughs))), 0, len(roughs) - 1)
    i0 = np.clip(np.floor(ri).astype(int), 0, len(roughs) - 2)
    f = (ri - i0)[:, None]
    stack = np.stack([_lookup_dir(m, R) for m in pref], 0)          # (levels, n, 3)
    rad = stack[i0, np.arange(len(R))] * (1 - f) + stack[i0 + 1, np.arange(len(R))] * f
    # DFGApprox (three.js), F0 = 0.04 x specular factor (ior 1.5), F90 = specular factor
    c0 = np.array([-1.0, -0.0275, -0.572, 0.022]); c1 = np.array([1.0, 0.0425, 1.04, -0.04])
    rr = rough[:, None] * c0 + c1
    a004 = np.minimum(rr[:, 0] ** 2, 2.0 ** (-9.28 * dotNV)) * rr[:, 0] + rr[:, 1]
    fa = -1.04 * a004 + rr[:, 2]
    fb = 1.04 * a004 + rr[:, 3]
    F0, F90 = 0.04 * SKIN_SPECULAR, SKIN_SPECULAR
    FssEss = F0 * fa + F90 * fb
    Ems = 1.0 - (fa + fb)
    Favg = F0 + (1.0 - F0) / 21.0
    Fms = FssEss * Favg / (1.0 - Ems * Favg)
    sheen = rad * FssEss[:, None] + (Fms * Ems)[:, None] * E
    return sheen, FssEss + Fms * Ems


def irradiance(coef, n):
    return np.clip(sh9(n) @ coef, 1e-4, None)


# ----------------------------------------------------------------------------- fill
def push_pull(img, w, levels=11, wrap_x=True):
    """Fill pixels with zero weight by pyramid push-pull; img (H, W, C), w (H, W) in [0, 1]."""
    pyr = [(img * w[..., None], w)]
    for _ in range(levels):
        ci, cw = pyr[-1]
        hh, ww = cw.shape
        if hh < 2 or ww < 2:
            break
        hh2, ww2 = hh // 2, ww // 2
        ci = ci[:hh2 * 2, :ww2 * 2].reshape(hh2, 2, ww2, 2, -1).sum((1, 3))
        cw = cw[:hh2 * 2, :ww2 * 2].reshape(hh2, 2, ww2, 2).sum((1, 3))
        # normalise to weights <= 1 so coarse levels carry averages
        s = np.maximum(cw, 1e-9)
        ci = ci / s[..., None] * np.minimum(cw, 1.0)[..., None]
        cw = np.minimum(cw, 1.0)
        pyr.append((ci, cw))
    ci, cw = pyr[-1]
    col = ci / np.maximum(cw, 1e-9)[..., None]
    for li in range(len(pyr) - 2, -1, -1):
        fi, fw = pyr[li]
        up = np.repeat(np.repeat(col, 2, 0), 2, 1)
        hh, ww = fw.shape
        up = np.pad(up, ((0, max(0, hh - up.shape[0])), (0, max(0, ww - up.shape[1])), (0, 0)), mode='edge')[:hh, :ww]
        # light blur of the upsampled level (separable 1-2-1) to avoid blockiness
        up = 0.25 * (np.roll(up, 1, 1) + 2 * up + np.roll(up, -1, 1)) if wrap_x else up
        up = 0.25 * (np.pad(up, ((1, 1), (0, 0), (0, 0)), mode='edge')[:-2] + 2 * up + np.pad(up, ((1, 1), (0, 0), (0, 0)), mode='edge')[2:])
        fcol = fi / np.maximum(fw, 1e-9)[..., None]
        col = fcol * fw[..., None] + up * (1 - fw[..., None])
    return col


# ----------------------------------------------------------------------------- photo-space helpers
def _erode(m, n):
    for _ in range(n):
        e = m.copy()
        e[1:] &= m[:-1]; e[:-1] &= m[1:]; e[:, 1:] &= m[:, :-1]; e[:, :-1] &= m[:, 1:]
        m = e
    return m


def dist_to(bad, rmax):
    """Euclidean distance (px) from each pixel to the nearest True pixel of `bad`, capped at rmax."""
    h, w = bad.shape
    pad = int(math.ceil(rmax))
    P = np.pad(bad, pad, mode='edge')
    d = np.full((h, w), float(rmax))
    offs = sorted(((dy, dx) for dy in range(-pad, pad + 1) for dx in range(-pad, pad + 1)
                   if 0 < dy * dy + dx * dx <= rmax * rmax), key=lambda o: o[0] ** 2 + o[1] ** 2)
    d[bad] = 0.0
    for dy, dx in offs:
        r = math.hypot(dy, dx)
        hit = P[pad + dy:pad + dy + h, pad + dx:pad + dx + w] & (d > r)
        d[hit] = r
    return d


def photo_zones(Lm, skin_raw):
    """Soft photo-space zones (H, W) in 0..1 where dark photo pixels are features, not shadow or stray
    hair: the traced brows (landmarks brow_R / brow_L), the lids from just above the crease to just
    below the lower lash line, and the skin seen through the parting (above the fringe's lower edge)."""
    from head import point_in_poly
    h, w = skin_raw.shape
    Y, X = np.mgrid[0:h, 0:w] + 0.5
    brow = np.zeros((h, w))
    for k in ('brow_R', 'brow_L'):
        if k in Lm:
            brow = np.maximum(brow, point_in_poly(X, Y, Lm[k]['polygon']).astype(float))
    eyes = np.zeros((h, w))
    for e in ('eye_R', 'eye_L'):
        cr = np.array(Lm[e]['crease'], float) + np.array([0.0, -4.0])
        lo = np.array(Lm[e]['lower'], float) + np.array([0.0, 4.0])
        eyes = np.maximum(eyes, point_in_poly(X, Y, np.vstack([cr, lo[::-1]])).astype(float))
    # the eyes' corners: the photo's darkest lid features (the lashes converging on the outer canthus, its shadow; the
    # caruncle) fall outside the skin mask, or into the hair mask, and the guard bands then left the corners to the
    # fill: a light, pink outer corner where the photo is dark (round 3: eye R outer canthus +31 levels)
    canthi = np.zeros((h, w))
    for e in ('eye_R', 'eye_L'):
        o = np.array(Lm[e]['outer'], float); i_ = np.array(Lm[e]['inner'], float)
        out_dir = np.sign(o[0] - i_[0])
        for c, r in ((o + np.array([out_dir * CANTHUS_ZONE_PX[2], 0.0]), CANTHUS_ZONE_PX[0]), (i_, CANTHUS_ZONE_PX[1])):
            canthi = np.maximum(canthi, (np.hypot(X - c[0], Y - c[1]) < r).astype(float))
    be = np.array(Lm['bangs_edge']['points'], float)
    part = (skin_raw & (Y < np.interp(X, be[:, 0], be[:, 1]) - 1.0) & (X > 535) & (X < 655)).astype(float)
    z = {'brow': C.gaussian_blur(brow, 0.8), 'eyes': C.gaussian_blur(eyes, 1.5), 'part': C.gaussian_blur(part, 0.8),
         'canthi': C.gaussian_blur(canthi, 1.5)}
    z['exempt'] = np.clip(np.maximum.reduce([z['brow'], z['eyes'], z['part'], z['canthi']]), 0.0, 1.0)
    return z


def junction_zone(Lm, hair, skin_raw, face_m):
    """Photo-space weight (0..1) of the hair/skin junction: hair-mask pixels within JUNCTION_PX of skin (or
    of the face outline's skin side) and skin pixels within JUNCTION_PX of hair, from the part down to the
    cheeks (not the ears, the hood or the background), fading out over the last px."""
    from head import point_in_poly
    h, w = hair.shape
    Y, X = np.mgrid[0:h, 0:w] + 0.5
    skinish = (skin_raw | face_m) & ~hair
    r = JUNCTION_PX[1] + 1.0
    d_to_skin = dist_to(skinish, r)            # hair pixels: how far the skin is
    d_to_hair = dist_to(hair, r)               # skin pixels: how far the hair is
    d = np.where(hair, d_to_skin, np.where(skinish, d_to_hair, r))
    jz = 1.0 - C.smoothstep(JUNCTION_PX[0], JUNCTION_PX[1], d)
    # into the hair only where it lies on the face (inside the face outline: the fringe tips on the forehead,
    # the temples, the canthus), else ~1 px: the side curtains hang off the cheeks and jaw, and their colour on
    # the skin would show as a painted streak from the side
    jz = np.where(hair & ~face_m, 1.0 - C.smoothstep(1.0, 2.0, d), jz)
    ears = np.zeros_like(hair)
    for k in ('ear_L', 'ear_R'):
        e = Lm[k]
        poly = np.array(e['outer'] + [e['attach_bottom'], e['attach_top']], float) if 'attach_top' in e else np.array(e['outer'], float)
        ears |= point_in_poly(X, Y, poly)
    # (nor the eyes and the brows: the colour mask counts the lash lines and the brows as hair; they have their
    # own rules)
    feats = np.zeros_like(hair)
    for e in ('eye_R', 'eye_L'):
        feats |= point_in_poly(X, Y, np.vstack([np.array(Lm[e]['upper'], float), np.array(Lm[e]['lower'], float)[::-1]]))
    for k in ('brow_R', 'brow_L'):
        if k in Lm:
            feats |= point_in_poly(X, Y, np.array(Lm[k]['polygon'], float))
    jz = jz * (1.0 - _dilate(ears, 3)) * (1.0 - _dilate(feats, 3)) * C.smoothstep(580.0, 592.0, Y) * \
        (1.0 - C.smoothstep(860.0, 875.0, Y))
    return C.gaussian_blur(jz, 0.7)


def _dilate(m, n):
    for _ in range(n):
        e = m.copy()
        e[1:] |= m[:-1]; e[:-1] |= m[1:]; e[:, 1:] |= m[:, :-1]; e[:, :-1] |= m[:, 1:]
        m = e
    return m


def sharpen_ratio(photo, mask):
    """Per-pixel luminance gain of a mild unsharp mask (photo space), applied where mask ~ 1."""
    lum = photo @ LW
    detail = lum - C.gaussian_blur(lum, SHARPEN_SIGMA)
    ratio = 1.0 + SHARPEN * detail / np.maximum(lum, 0.03)
    return 1.0 + (np.clip(ratio, 0.7, 1.35) - 1.0) * mask


def lip_thin_uv(uv, Lm):
    """Photo positions (N, 2) -> where the skin texture reads the photo for them: the photo's mouth with the lips a
    little less thick (head_shape.MouthThinning, photo px: the thinned vermilion shows the traced one, the skin band
    just outside each border stretches to fill; identity elsewhere). bake() takes every photo-derived input of a texel
    there (colour, masks, sharpening, glints, the lips' sheen and roughness zone, the calibration ratio); the head's
    relief and the fit's vermilion targets use the same map."""
    import head_shape as HS
    out = np.array(uv, float, copy=True)
    out[:, 1] = HS.photo_mouth_thinning(Lm).source_y(out[:, 0], out[:, 1])
    return out


def lip_thin_image(img, Lm, pad=24):
    """A photo-space image (H, W[, C]) with its mouth as the skin texture shows it (lip_thin_uv per pixel centre,
    bilinear): the photo the head reproduces at the photo framing, for comparisons and calibration against the photo
    around the mouth (a capture of the slimmer lips vs the plain photo is lip against skin along both borders)."""
    import head_shape as HS
    th = HS.photo_mouth_thinning(Lm)
    out = np.array(img, np.float64, copy=True)
    m = Lm['mouth']
    pts = np.array(m['upper_vermilion'] + m['lower_vermilion'], float)
    x0, x1 = int(pts[:, 0].min()) - 2, int(pts[:, 0].max()) + 3
    y0, y1 = int(pts[:, 1].min() - max(th.band) - pad), int(pts[:, 1].max() + max(th.band) + pad)
    Y, X = np.mgrid[y0:y1, x0:x1] + 0.5
    uv = np.stack([X.ravel(), th.source_y(X.ravel(), Y.ravel())], -1)
    sub = C.sample_bilinear(out if out.ndim == 3 else out[..., None], uv)
    out[y0:y1, x0:x1] = sub.reshape(Y.shape + out.shape[2:]) if out.ndim == 3 else sub.reshape(Y.shape)
    return out


def feature_uv(uv, Lm):
    """Photo positions (N, 2) -> where the skin texture reads the photo for them: the photo with the user's deliberate
    changes, the lips a little less thick (lip_thin_uv) and the eyes a little more open (head_shape.EyeOpening: the
    opened lids show the traced ones, the skin band beyond each lid compresses to make room; x is kept). The head's
    geometry (head.HeadBuilder: opened_eyes, the thinned mouth) takes the same shapes."""
    import head_shape as HS
    return HS.eye_open_source(lip_thin_uv(uv, Lm), Lm)


def feature_image(img, Lm, pad=4):
    """A photo-space image (H, W[, C]) as the skin texture reproduces it at the photo framing (feature_uv per pixel
    centre, bilinear): the photo with the slimmer lips and the more open eyes, for comparisons and calibration against
    the photo (inside the eye openings the traced eye is stretched onto the opened one: not what the 3D eyes show)."""
    import head_shape as HS
    out = lip_thin_image(img, Lm)
    src = np.array(out, np.float64, copy=True)
    for e, op in HS.photo_eye_openings(Lm).items():
        pts = np.array(Lm[e]['upper'] + Lm[e]['lower'] + Lm[e]['crease'], float)
        x0, x1 = int(pts[:, 0].min()) - pad, int(pts[:, 0].max()) + pad + 1
        y0 = int(pts[:, 1].min() - op.band[0]) - pad
        y1 = int(pts[:, 1].max() + op.band[1]) + pad + 1
        Y, X = np.mgrid[y0:y1, x0:x1] + 0.5
        uv = np.stack([X.ravel(), op.source_y(X.ravel(), Y.ravel())], -1)
        sub = C.sample_bilinear(src if src.ndim == 3 else src[..., None], uv)
        out[y0:y1, x0:x1] = sub.reshape(Y.shape + out.shape[2:]) if out.ndim == 3 else sub.reshape(Y.shape)
    return out


def _grey_close3(a):
    """3x3 grey closing (max then min): fills one-texel holes in the weight map."""
    p = np.pad(a, 1, mode='edge')
    mx = np.max([p[dy:dy + a.shape[0], dx:dx + a.shape[1]] for dy in range(3) for dx in range(3)], 0)
    p = np.pad(mx, 1, mode='edge')
    return np.min([p[dy:dy + a.shape[0], dx:dx + a.shape[1]] for dy in range(3) for dx in range(3)], 0)


def _blur_wrap(a, sigma, pad=48):
    """Gaussian blur in texture space with the cylinder's horizontal wrap (u = 0 and 1 meet)."""
    pad = min(pad, a.shape[1] // 2)
    padw = ((0, 0), (pad, pad)) + ((0, 0),) * (a.ndim - 2)
    return C.gaussian_blur(np.pad(a, padw, mode='wrap'), sigma)[:, pad:-pad]


def _bbox(mask, pad, size):
    ys, xs = np.where(mask)
    return (max(int(ys.min()) - pad, 0), min(int(ys.max()) + pad + 1, size),
            max(int(xs.min()) - pad, 0), min(int(xs.max()) + pad + 1, size))


def lid_closed_geometry(P, D, N, cov, moving):
    """Per texel of the blink morph at w = 1: the largest stretch closed / open (how much the closing lid
    spreads the texel, in its most stretched direction) and the closed surface normal (texture-space finite
    differences of the rest and closed positions, oriented like the rest normal N). 1 and N where nothing
    moves."""
    ratio = np.ones(cov.shape)
    n_cl = N.copy()
    if not moving.any():
        return ratio, n_cl
    y0, y1, x0, x1 = _bbox(moving, 8, cov.shape[0])
    cv = cov[y0:y1, x0:x1]
    Pr = np.where(cv[..., None], P[y0:y1, x0:x1], np.nan)
    Pq = Pr + D[y0:y1, x0:x1]

    def cross(G):
        return np.cross(np.gradient(G, axis=1), np.gradient(G, axis=0))
    c0, c1 = cross(Pr), cross(Pq)
    a0, a1 = np.linalg.norm(c0, axis=-1), np.linalg.norm(c1, axis=-1)
    # largest stretch of the deformation (rest -> closed tangent plane): the lid's skin is pulled one way
    # (down over the eye) while its width barely changes, and near the canthi it shears
    gu0, gv0 = np.gradient(Pr, axis=1), np.gradient(Pr, axis=0)
    gu1, gv1 = np.gradient(Pq, axis=1), np.gradient(Pq, axis=0)
    A11, A22, A12 = (gu0 * gu0).sum(-1), (gv0 * gv0).sum(-1), (gu0 * gv0).sum(-1)
    B11, B22, B12 = (gu1 * gu1).sum(-1), (gv1 * gv1).sum(-1), (gu1 * gv1).sum(-1)
    dA, dB = A11 * A22 - A12 ** 2, B11 * B22 - B12 ** 2
    tr = A11 * B22 + A22 * B11 - 2.0 * A12 * B12
    lam = (tr + np.sqrt(np.clip(tr ** 2 - 4.0 * dA * dB, 0.0, None))) / np.maximum(2.0 * dA, 1e-30)
    r = np.sqrt(np.clip(lam, 0.0, None))
    ok = np.isfinite(r) & cv & (dA > 0)
    # (smoothed: finite differences across the triangles' edges are noisy)
    wgt = ok.astype(float)
    r = C.gaussian_blur(np.where(ok, r, 0.0), 2.0) / np.maximum(C.gaussian_blur(wgt, 2.0), 1e-6)
    ratio[y0:y1, x0:x1] = np.where(cv, r, 1.0)
    # closed normal: the rest normal turned by the rotation that takes the rest finite-difference normal to
    # the closed one (keeps the mesh's smooth vertex normals where nothing moves)
    nf0 = c0 / np.maximum(a0, 1e-14)[..., None]
    nf1 = c1 / np.maximum(a1, 1e-14)[..., None]
    nr = N[y0:y1, x0:x1]
    sgn = np.sign(np.sum(nf0 * nr, -1))[..., None]
    nf0, nf1 = nf0 * sgn, nf1 * sgn
    ok3 = ok & np.isfinite(nf0).all(-1) & np.isfinite(nf1).all(-1)
    nf0 = np.where(ok3[..., None], nf0, nr)
    nf1 = np.where(ok3[..., None], nf1, nr)
    nf0 = C.gaussian_blur(nf0, 1.5); nf1 = C.gaussian_blur(nf1, 1.5)
    nf0 /= np.maximum(np.linalg.norm(nf0, axis=-1, keepdims=True), 1e-9)
    nf1 /= np.maximum(np.linalg.norm(nf1, axis=-1, keepdims=True), 1e-9)
    # rotate nr by the rotation nf0 -> nf1 (Rodrigues)
    ax = np.cross(nf0, nf1)
    sn = np.linalg.norm(ax, axis=-1, keepdims=True)
    cs = np.sum(nf0 * nf1, -1, keepdims=True)
    k_ = ax / np.maximum(sn, 1e-12)
    rot = nr * cs + np.cross(k_, nr) * sn + k_ * np.sum(k_ * nr, -1, keepdims=True) * (1 - cs)
    rot = np.where(sn > 1e-9, rot, nr)
    n_cl[y0:y1, x0:x1] = np.where(cv[..., None], rot, nr)
    return ratio, n_cl


def crease_offsets(photo, Lm):
    """Per eye: vertical offset (photo px, + = down) of the photo's dark crease line from the traced crease
    (landmarks eye_*.crease): over the lid's central columns, the row within 3 px of the trace (and above the
    lash line) where the luminance dips most below its neighbours 1 px above and below (a thin dark line, not
    the lash line's edge); the median over the columns with a clear dip."""
    lum = photo @ LW
    out = {}
    for e in ('eye_R', 'eye_L'):
        up = np.array(Lm[e]['upper'], float); cr = np.array(Lm[e]['crease'], float)
        ou, oc = np.argsort(up[:, 0]), np.argsort(cr[:, 0])
        xa, xb = up[:, 0].min(), up[:, 0].max()
        offs = []
        for x in np.arange(xa + 0.2 * (xb - xa), xb - 0.2 * (xb - xa) + 0.01, 1.0):
            my = np.interp(x, up[ou, 0], up[ou, 1]); cy = np.interp(x, cr[oc, 0], cr[oc, 1])
            ys = np.arange(cy - 3.0, cy + 3.01, 0.25)
            ys = ys[ys < my - 3.0]
            if len(ys) < 4:
                continue

            def prof(yy):
                pts = np.stack([np.full_like(yy, x), yy], 1)
                return sum(C.sample_bilinear(lum[..., None], pts + np.array([dx, 0.0]))[:, 0] for dx in (-1.0, 0.0, 1.0)) / 3.0
            dip = prof(ys) - 0.5 * (prof(ys - 1.0) + prof(ys + 1.0))
            i = int(np.argmin(dip))
            if dip[i] < -0.02:
                offs.append(ys[i] - cy)
        out[e] = float(np.median(offs)) if len(offs) >= 5 else 0.0
    return out


_CREASE_ROWS = {}


def crease_rows(photo, Lm):
    """Per eye: the photo's dark crease line column by column, as (xs, ys) photo px sorted by x (1 px steps over the
    traced crease's span). Each column takes the row (traced crease -1.5 .. +4.5 px, above the lash line) where the
    luminance dips most below its neighbours 1 px above and below, if it dips by more than CREASE_DIP; other columns
    take the median offset (crease_offsets); the offsets are then smoothed along the lid (CREASE_SMOOTH_PX, weighted
    by the dip) and kept within CREASE_DEV_PX of the median. The dark line leaves the median offset by up to 2 px
    toward the canthi (Kyle's left lid, medial third: 3.25 px below the trace, not 1.25): a single offset let the
    blink's band reach into the crease there."""
    key = (photo.shape, round(float(photo.mean()), 9))
    if key in _CREASE_ROWS:
        return _CREASE_ROWS[key]
    lum = photo @ LW
    med = crease_offsets(photo, Lm)
    out = {}
    for e in ('eye_R', 'eye_L'):
        up = np.array(Lm[e]['upper'], float); cr = np.array(Lm[e]['crease'], float)
        ou, oc = np.argsort(up[:, 0]), np.argsort(cr[:, 0])
        xs = np.arange(np.ceil(cr[:, 0].min()), np.floor(cr[:, 0].max()) + 0.01, 1.0)
        off = np.full(len(xs), med[e]); wt = np.zeros(len(xs))
        for k, x in enumerate(xs):
            my = np.interp(x, up[ou, 0], up[ou, 1]); cy = np.interp(x, cr[oc, 0], cr[oc, 1])
            ys = np.arange(cy - 1.5, cy + 4.51, 0.25)
            ys = ys[ys < my - 2.0]
            if len(ys) < 4:
                continue

            def prof(yy):
                pts = np.stack([np.full_like(yy, x), yy], 1)
                return sum(C.sample_bilinear(lum[..., None], pts + np.array([dx, 0.0]))[:, 0] for dx in (-1.0, 0.0, 1.0)) / 3.0
            dip = prof(ys) - 0.5 * (prof(ys - 1.0) + prof(ys + 1.0))
            i = int(np.argmin(dip))
            if dip[i] < -CREASE_DIP:
                off[k] = ys[i] - cy
                wt[k] = -dip[i]
        # smooth (the dip-weighted offsets, the median where no column has a clear dip nearby)
        g = np.exp(-0.5 * ((xs[:, None] - xs[None, :]) / CREASE_SMOOTH_PX) ** 2)
        num = g @ (wt * off) + 0.005 * med[e]
        den = g @ wt + 0.005
        sm = np.clip(num / den, med[e] - CREASE_DEV_PX, med[e] + CREASE_DEV_PX)
        out[e] = (xs, np.interp(xs, cr[oc, 0], cr[oc, 1]) + sm)
    _CREASE_ROWS[key] = out
    return out


def lid_band(alb, w, idx, k_lid, mvd, lid_up, uvp, uvp_closed, Lm, brow_t, ear_t, E, E_cl, T_sc, photo, dbg, no_seed=None):
    """The upper lids' moving band (k_lid > 0: texels the closing lid spreads over the eye) takes the colour
    of the lid skin around it: the photo's diffuse of the unmoved lid skin above the crease (LID_SEED_PX; push-pull),
    turned into albedo for a lid between open and closed (its irradiance open and closed differ by up to 1.5x: the
    morph turns skin that faces down under the brow onto the eyeball), with grain laid out where the closed lid shows
    it. Of the photo's own lid it keeps, as a smooth luminance tone on the lid skin's colour (LID_TONE_SIGMA), the lash
    line's shadow above the margin (LID_LASH_KEEP) and a little of the pretarsal shade (LID_BAND_KEEP); the crease
    line (crease_rows, at LID_CREASE_KEEP, deepened by CREASE_GAIN) no longer moves (round 3: the blink stops below
    it), and the margin row (it moves without stretching) keeps the photo's lash line."""
    full = np.zeros((TEX, TEX), bool)
    full[idx] = mvd > 0.01
    y0, y1, x0, x1 = _bbox(full, 64, TEX)
    Td = (1.0 - T_sc)[:, None]
    Dr = alb * E * Td                                   # the photo's diffuse (sheen taken out)
    seed_t = (mvd < 0.01) & (w > 0.6) & (brow_t < 0.3) & ~ear_t
    if no_seed is not None:
        seed_t &= ~no_seed                                           # (not the hair's edge: its wisps)
    # around the eyes only the lid skin above the crease seeds the band (LID_SEED_PX above the photo's crease line):
    # not the crease itself (since the blink stops below it, head.blink_offsets, it no longer moves, and its dark row
    # would seed the closed lid's colour), nor the canthi and the lower lid (the band is UV-mapped by its closed
    # shape, over the eye opening: the push-pull reached the red canthi and the under-eye shadow from there)
    rows = crease_rows(photo, Lm)
    offs = crease_offsets(photo, Lm)
    for e in ('eye_R', 'eye_L'):
        xs_c, ys_c = rows[e]
        lo = np.array(Lm[e]['lower'], float); lo = lo[np.argsort(lo[:, 0])]
        cy = np.interp(uvp[:, 0], xs_c, ys_c)
        zone = (uvp[:, 0] > xs_c[0] - 3.0) & (uvp[:, 0] < xs_c[-1] + 3.0) & (uvp[:, 1] > cy - 14.0) & \
            (uvp[:, 1] < np.interp(uvp[:, 0], lo[:, 0], lo[:, 1]) + 10.0)
        lid_skin = (uvp[:, 1] >= cy - LID_SEED_PX[1]) & (uvp[:, 1] <= cy - LID_SEED_PX[0])
        seed_t &= ~zone | lid_skin
    S = np.zeros((TEX, TEX)); S[idx] = seed_t
    A = np.zeros((TEX, TEX, 3)); A[idx] = Dr
    fill = np.zeros((TEX, TEX, 3))
    fill[y0:y1, x0:x1] = push_pull(A[y0:y1, x0:x1] * S[y0:y1, x0:x1, None], S[y0:y1, x0:x1], levels=8)
    D_fill = fill[idx]
    E_mix = E ** (1.0 - LID_E_MIX) * E_cl ** LID_E_MIX
    # skin grain where the closed lid shows it (photo space of the closed lid, ~1.2 px cells): grain laid out in
    # texture space would stretch into streaks with the lid
    mv_t = mvd > 0.01
    gx0, gy0 = np.floor(uvp_closed[mv_t].min(0)) - 4.0
    gx1, gy1 = np.ceil(uvp_closed[mv_t].max(0)) + 4.0
    ss = 4.0
    gn = C.value_noise((int((gy1 - gy0) * ss), int((gx1 - gx0) * ss)), max(gx1 - gx0, gy1 - gy0) / 1.0, seed=17, octaves=2)
    g_cl = C.sample_bilinear(gn[..., None], (uvp_closed - np.array([gx0, gy0])) * ss)[:, 0] - 0.5
    alb_fill = D_fill / (E_mix * Td) * (1.0 + LID_GRAIN * g_cl)[:, None]
    ratio = np.clip((Dr @ LW) / np.maximum(D_fill @ LW, 1e-6), 0.25, 1.0)
    ratio_px = ratio.copy()
    # on the band, the photo's darkening is kept only as a smooth tone (texture space, LID_TONE_SIGMA texels; the band
    # is mapped by its closed shape, head.lid_uv_shift): its fine detail would streak over the 5-10x stretched lid
    R_ = np.zeros((TEX, TEX)); W_ = np.zeros((TEX, TEX))
    R_[idx] = ratio * k_lid; W_[idx] = k_lid
    sub = (slice(y0, y1), slice(x0, x1))
    R_s = np.ones((TEX, TEX))
    R_s[sub] = C.gaussian_blur(R_[sub], LID_TONE_SIGMA) / np.maximum(C.gaussian_blur(W_[sub], LID_TONE_SIGMA), 1e-6)
    ratio = ratio + (R_s[idx] - ratio) * k_lid
    keep = np.zeros(len(alb))
    crease_w = np.zeros(len(alb))
    for e in ('eye_R', 'eye_L'):
        up = np.array(Lm[e]['upper'], float); cr = np.array(Lm[e]['crease'], float)
        ou, oc = np.argsort(up[:, 0]), np.argsort(cr[:, 0])
        xs = uvp[:, 0]
        my = np.interp(xs, up[ou, 0], up[ou, 1])
        cy = np.interp(xs, rows[e][0], rows[e][1])                  # the dark line, column by column
        cx0, cx1 = cr[:, 0].min(), cr[:, 0].max()
        inx = C.smoothstep(cx0, cx0 + 4.0, xs) * (1.0 - C.smoothstep(cx1 - 4.0, cx1, xs))
        near = lid_up & (xs > cx0 - 2) & (xs < cx1 + 2)
        cm = np.exp(-0.5 * ((uvp[:, 1] - cy) / LID_CREASE_SIGMA) ** 2) * inx * near
        prox = (1.0 - C.smoothstep(1.0, LID_LASH_PX, my - uvp[:, 1])) * near
        keep = np.maximum(keep, np.maximum(LID_CREASE_KEEP[e] * cm, LID_LASH_KEEP * prox))
        crease_w = np.maximum(crease_w, cm * (CREASE_GAIN[e] - 1.0))
        print(f'[tex] lid {e}: photo crease {offs[e]:+.2f} px from the traced one (median); '
              f'{int(((k_lid > 0.5) & near).sum())} texels -> lid skin', flush=True)
    # the band itself keeps the photo's pretarsal tone (smoothed above): open, it reads as in the photo; closed, it is
    # a smooth gradient, darker toward the lashes
    keep = np.maximum(keep, LID_BAND_KEEP * k_lid)
    mod = 1.0 - keep * (1.0 - ratio)
    k = k_lid[:, None]
    out = alb * (1.0 - k) + alb_fill * mod[:, None] * k
    # the crease line renders lighter than the photo's (a 1-2 px line under the sky sheen, minified): its darkening
    # relative to the lid skin is raised to the power CREASE_GAIN (per eye; 1 = as the photo)
    out = out * (ratio_px ** crease_w)[:, None]
    dbg['k_lid'] = k_lid
    dbg['lid_keep'] = keep
    dbg['E_cl_g'] = E_cl[:, 1]
    return out


def nose_chroma(alb, uvp, facing, w, Lm, dbg):
    """The nose's flanks and alae as the photo saw them obliquely: the sky sheen taken out of them is large at
    grazing angles (and their shadowed sides redden), so they delit far redder (albedo R/G 5-8) than the frontal
    nose (~4.8; the cheeks 3.4-3.8) and read sunburnt in profile, where they face the camera with little sheen.
    Their albedo R/G is capped at NOSE_RG_MAX x the frontal nose's and NOSE_CHEEK_MAX x the cheeks', fully below
    NOSE_OBLIQUE[0] and not at all above NOSE_OBLIQUE[1] (luminance kept; the frontal nose, and so the photo
    framing's, is left as it is). NOSE_SPEC (the nose's share of the sky sheen) does the rest."""
    from head import point_in_poly
    nz = Lm['nose']
    poly = np.array([nz['nasion'], nz['alar_outer_L'], nz['alar_base_L'], nz['subnasale'], nz['alar_base_R'],
                     nz['alar_outer_R']], float)
    Y, X = np.mgrid[0:C.IMG_H, 0:C.IMG_W] + 0.5
    m = C.sample_bilinear(C.gaussian_blur(point_in_poly(X, Y, poly).astype(float), 3.0)[..., None], uvp)[:, 0]
    g = np.maximum(alb[:, 1], 1e-6)
    rg, bg = alb[:, 0] / g, alb[:, 2] / g
    lum = alb @ LW
    front = (m > 0.8) & (facing > 0.8) & (w > 0.8)
    if front.sum() < 50:
        C.degraded('skin bake', 'too few frontal nose texels for the oblique nose colour: left as delit')
        return alb
    front &= lum > 0.5 * np.median(lum[front])                       # not the nostrils
    ref = float(np.median(rg[front]))
    # (and at most NOSE_CHEEK_MAX x the cheeks': the frontal nose's albedo is itself redder than the photo shows,
    # its strong frontal sheen was taken out of it)
    cheeks = ((np.hypot(uvp[:, 0] - 500, uvp[:, 1] - 765) < 25) | (np.hypot(uvp[:, 0] - 660, uvp[:, 1] - 765) < 25)) & \
        (facing > 0.6) & (w > 0.8)
    cheek_rg = float(np.median(rg[cheeks])) if cheeks.sum() > 50 else ref
    cap = min(NOSE_RG_MAX * ref, NOSE_CHEEK_MAX * cheek_rg)
    t = m * (1.0 - C.smoothstep(*NOSE_OBLIQUE, facing)) * (w > 0.0)
    rg_new = np.exp(np.log(rg) - t * np.maximum(0.0, np.log(rg) - np.log(cap)))
    g_new = lum / (LW[0] * rg_new + LW[1] + LW[2] * bg)
    out = np.where((t > 0)[:, None], np.stack([rg_new * g_new, g_new, bg * g_new], 1), alb)
    sel = t > 0.5
    print(f'[tex] nose seen obliquely: {int(sel.sum())} texels, R/G {np.median(rg[sel]) if sel.any() else 0:.2f} -> '
          f'{np.median(rg_new[sel]) if sel.any() else 0:.2f} (frontal nose {ref:.2f}, cheeks {cheek_rg:.2f}, cap {cap:.2f})', flush=True)
    dbg['nose_t'] = t
    return out


def _extend_smooth(val, w, sigma, fallback):
    """val (H, W[, C]) known with weight w (H, W), extended outward by a normalised Gaussian convolution (sigma texels, the
    cylinder's wrap in u; computed at a quarter of the resolution: the result is low-frequency), turning into `fallback`
    where no known texel lies within ~2.5 sigma. Smooth where push_pull's coarse levels are blocky."""
    v = val if val.ndim == 3 else val[..., None]
    fb = fallback if fallback.ndim == 3 else fallback[..., None]
    H, W = w.shape
    k = 4
    hh, ww = H // k, W // k
    wd = w[:hh * k, :ww * k].reshape(hh, k, ww, k).mean((1, 3))
    vd = (v[:hh * k, :ww * k] * w[:hh * k, :ww * k, None]).reshape(hh, k, ww, k, -1).mean((1, 3))
    num = _blur_wrap(vd, sigma / k, pad=ww // 2)
    den = _blur_wrap(wd, sigma / k, pad=ww // 2)
    ext = num / np.maximum(den, 1e-9)[..., None]
    a = C.smoothstep(0.002, 0.02, den)[..., None]
    ext = ext * a + (1 - a) * fb[:hh * k:k, :ww * k:k]
    # back to full resolution (bilinear: repeat, then a box of the same width)
    up = np.repeat(np.repeat(ext, k, 0), k, 1)
    up = np.pad(up, ((0, H - up.shape[0]), (0, W - up.shape[1]), (0, 0)), mode='edge')
    up = _blur_wrap(up, 0.6 * k, pad=4 * k)
    out = up if val.ndim == 3 else up[..., 0]
    return out


def side_shading(A, Wt, ref_seed, side_t, texel_mm):
    """The face's sides: the photo's skin darkens toward the projection's side edge (the hanging hair's shade, and
    on Kyle's left the light falling off faster than the subject light's), and that was delit as albedo; in
    profile the fill met it as a two-tone cheek and jaw. Within SEAM_MM of the side edge (side_t: 0..1 where this
    applies), the photo albedo's darkness relative to the face's clean skin (A_ref, push-pull of central skin
    seen squarely) moves into an occlusion factor OX (1 SEAM_MM inside, all of it at the edge): the albedo meets
    the fill without a step (side_continuation carries the shading on into the fill). Also pulls the chroma
    toward the clean skin's (SEAM_CHROMA at the edge). Returns OX (the photo side's occlusion factor), the photo
    albedo for the render (A_c: chroma pulled) and for seeding the fill (A_c / OX), and the edge ramp t."""
    ref = push_pull(np.where(ref_seed[..., None] > 0, A, 0.0), ref_seed)
    ref = _extend_smooth(A, ref_seed.astype(float), SEAM_SMOOTH_MM / texel_mm, ref)
    photo = (Wt > 0.5).astype(float)
    lum_s = _blur_wrap((A @ LW) * photo, 3.0) / np.maximum(_blur_wrap(photo, 3.0), 1e-6)
    rho = np.clip(lum_s / np.maximum(ref @ LW, 1e-6), SEAM_RHO_MIN, 1.0)
    sig = 0.5 * SEAM_MM / texel_mm
    inner = _blur_wrap(Wt, sig)                                       # ~1 deep inside, ~0.5 at the edge
    t = side_t * np.clip((1.0 - inner) / 0.5, 0.0, 1.0)
    OX = np.where(Wt > 0.02, rho ** t, 1.0)
    # chroma toward the clean skin's (luminance kept)
    lum_a = np.maximum(A @ LW, 1e-6)
    ch_a = A / lum_a[..., None]
    ch_r = ref / np.maximum(ref @ LW, 1e-6)[..., None]
    k = (SEAM_CHROMA * t)[..., None]
    A_c = lum_a[..., None] * np.exp(np.log(np.maximum(ch_a, 1e-6)) * (1 - k) + np.log(np.maximum(ch_r, 1e-6)) * k)
    A_c = np.where((t > 0)[..., None], A_c, A)
    return OX, A_c, A_c / np.maximum(OX, 1e-6)[..., None], t


def skin_detail(A, src_m, texel_mm, seed=23):
    """Skin detail for the fill: the log-detail (per channel, finer than DETAIL_SIGMA_MM) of the photo albedo A over
    plain, squarely seen cheek skin (src_m), synthesised over the whole texture from random patches of it (raised-
    cosine windows overlapping by half, the sum normalised by the root of the summed squared weights so the contrast
    stays even; random horizontal flips; wrapping in u like the cylinder). Returns D (H, W, 3): multiply the fill's
    smooth albedo by exp(D)."""
    H, W = src_m.shape
    wm = src_m.astype(float)
    sig = DETAIL_SIGMA_MM / texel_mm
    la = np.log(np.maximum(A, 1e-4))
    lp = C.gaussian_blur(la * wm[..., None], sig) / np.maximum(C.gaussian_blur(wm, sig), 1e-6)[..., None]
    Dsrc = np.where(src_m[..., None], la - lp, 0.0)
    h = max(8, int(round(0.5 * DETAIL_PATCH_MM / texel_mm)))
    while W % h:
        h -= 1
    P = 2 * h
    ii = np.pad(np.cumsum(np.cumsum(wm, 0), 1), ((1, 0), (1, 0)))
    S = ii[P:, P:] - ii[:-P, P:] - ii[P:, :-P] + ii[:-P, :-P]       # sum over the P x P patch at each top-left corner
    ys, xs = np.nonzero(S >= P * P - 0.5)
    if len(ys) < 50:
        C.degraded('skin bake', f'skin detail: only {len(ys)} cheek patches of {P} texels in the photo: the fill keeps the '
                   'value-noise grain only')
        return np.zeros((H, W, 3))
    # (the source's own contrast, for the log)
    sd = float(np.sqrt(np.mean(Dsrc[src_m] ** 2)))
    rng = np.random.default_rng(seed)
    t = (np.arange(P) + 0.5) / P
    w1 = np.sin(np.pi * t) ** 2
    win = w1[:, None] * w1[None, :]
    acc = np.zeros((H + 2 * P, W, 3))
    wsq = np.zeros((H + 2 * P, W))
    for oy in range(-h, H + h, h):
        rows = slice(oy + P, oy + 2 * P)
        for ox in range(0, W, h):
            k = int(rng.integers(len(ys)))
            sp = Dsrc[ys[k]:ys[k] + P, xs[k]:xs[k] + P]
            if rng.random() < 0.5:
                sp = sp[:, ::-1]
            cols = (ox + np.arange(P)) % W
            acc[rows, cols] += sp * win[..., None]
            wsq[rows, cols] += win * win
    D = acc[P:P + H] / np.sqrt(np.maximum(wsq[P:P + H], 1e-6))[..., None]
    print(f'[tex] skin detail: {len(ys)} cheek patches of {P} texels ({P * texel_mm:.1f} mm), detail rms {sd:.3f} '
          f'(log), synthesised rms {float(np.sqrt(np.mean(D ** 2))):.3f}', flush=True)
    return D


def side_continuation(occ_d, occ_s, occ, OX, wbf, Sb, side_m, texel_mm, cam_vis):
    """The face's sides beyond what the photo decides (its texels, wbf, and the fill texels whose shadow it
    measured, Sb): the shading there starts from the decided edge's (OX on photo texels, the measured shadow on
    the others) and turns into the fill's own occlusion over SEAM_MM, both for its diffuse and in the map (no
    band of photo shadow between the cheek and a lighter fill behind it, no step in the base colour)."""
    known = np.clip(np.maximum(wbf, Sb), 0.0, 1.0)
    shade = np.where(wbf > 0.5, OX, occ_d)
    wk = known * (known > 0.3) * (side_m > 0.02)
    if not wk.any():
        return occ_d, occ_s
    ext = push_pull(np.where(wk[..., None] > 0, shade[..., None], 0.0), wk)[..., 0]
    ext = np.clip(_extend_smooth(shade, wk, SEAM_SMOOTH_MM / texel_mm, ext), SEAM_RHO_MIN, 1.0)
    u = np.clip(1.0 - _blur_wrap(known, 0.5 * SEAM_MM / texel_mm) / 0.5, 0.0, 1.0)
    occ_tot = ext * (1.0 - u) + occ * u
    # (not where the photo camera sees the fill: the photo framing keeps its look)
    sw = side_m * (1.0 - known) * (1.0 - cam_vis)
    return occ_d + (occ_tot - occ_d) * sw, occ_s + (occ_tot - occ_s) * sw


# ----------------------------------------------------------------------------- main bake
def bake(hb=None, X=None, faces=None, uv_loops=None, save=True, debug_dir=None, ao_image=None):
    """hb: a finished head.HeadBuilder (or pass X char-frame verts, faces, per-loop uvs)."""
    t0 = time.time()
    if hb is not None:
        import head as HD
        X = hb.F.canon_to_char(hb.V)
        faces = [tuple(int(i) for i in f) for f in hb.faces]
        uv_loops = hb.uv_head(hb.V, faces)
        ear_X, ear_F, ear_uv = [], [], []
        base = len(X)
        for P, Fe, UVl, side in hb.ears:
            Xe = hb.F.canon_to_char(P)
            ear_X.append(Xe)
            ear_F.extend(tuple(int(i) + base for i in f) for f in Fe)
            ear_uv.append(UVl)                # per-loop, the ear's own islands (head.ear_atlas_loops)
            base += len(Xe)
        X = np.vstack([X] + ear_X)
        faces = faces + ear_F
        uv_loops = np.vstack([uv_loops] + ear_uv)
    # triangulate (quads -> 2 tris), keeping per-corner uvs
    tri_v, tri_uv = [], []
    li = 0
    for f in faces:
        n = len(f)
        cu = uv_loops[li:li + n]
        for k in range(1, n - 1):
            tri_v.append((f[0], f[k], f[k + 1]))
            tri_uv.append((cu[0], cu[k], cu[k + 1]))
        li += n
    tri_v = np.array(tri_v)
    tri_uv = np.array(tri_uv)
    # (the ears' lateral and cranial sides have their own islands: no texel is shared, no raster order needed)
    # vertex normals
    fn = np.cross(X[tri_v[:, 1]] - X[tri_v[:, 0]], X[tri_v[:, 2]] - X[tri_v[:, 0]])
    vn = np.zeros_like(X)
    for k in range(3):
        np.add.at(vn, tri_v[:, k], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
    print(f'[tex] {len(tri_v)} triangles ({time.time() - t0:.1f}s)', flush=True)

    # --- z-buffer of the head from the photo camera
    px, depth = C.project(X)
    zb = zbuffer(px[tri_v], depth[tri_v], C.IMG_W, C.IMG_H)
    print(f'[tex] z-buffer ({time.time() - t0:.1f}s)', flush=True)

    # --- UV raster: position + normal per texel
    uvpix = np.stack([tri_uv[..., 0] * TEX, (1.0 - tri_uv[..., 1]) * TEX], -1)
    # faces across the cylinder's back seam carry u > 1 (the texture repeats): rasterise them a second
    # time one texture-width to the left, or the first texel columns stay unbaked (a light stripe down
    # the back of the neck, without occlusion)
    wrap = uvpix[:, :, 0].max(1) > TEX
    if wrap.any():
        shifted = uvpix[wrap].copy()
        shifted[..., 0] -= TEX
        uvpix = np.concatenate([uvpix, shifted])
        tri_v = np.concatenate([tri_v, tri_v[wrap]])
    # where each vertex goes when the lids close (the blink morphs at w = 1, character frame): the lid
    # skin the closing lid stretches over the eye gets the lid's own colour (below)
    D_close = np.zeros_like(X)
    if hb is not None:
        blink = getattr(hb, 'blink', None)
        if not blink or 1 not in blink or -1 not in blink:
            C.degraded('skin bake', 'head.HeadBuilder.blink (the blink morph offsets) is missing: the closed '
                       'lids keep the photo band stretched over them')
        else:
            nh = len(hb.V)
            D_close[:nh] = hb.F.canon_to_char(hb.V + blink[1] + blink[-1]) - hb.F.canon_to_char(hb.V)
    cov, (P, N, Dcl), tid = rasterize(uvpix, [X[tri_v], vn[tri_v], D_close[tri_v]], TEX)
    N /= np.maximum(np.linalg.norm(N, axis=2, keepdims=True), 1e-12)
    print(f'[tex] uv raster: {int(cov.sum())} texels ({time.time() - t0:.1f}s)', flush=True)
    nhead_v = len(hb.V) if hb is not None else len(X)
    ear_mask = np.zeros((TEX, TEX), bool)
    ear_mask[cov] = tri_v[tid[cov], 0] >= nhead_v

    # --- photo lookup
    photo = C.photo()
    Lm = C.landmarks()
    from head import point_in_poly
    skin_raw = C.read_mask('skin') > 0.5
    skin = _erode(skin_raw, SKIN_ERODE)
    hair = C.read_mask('hair') > 0.5
    dark = (photo.max(-1) < 0.16) & ~(C.read_mask('face') > 0.5)
    zones = photo_zones(Lm, skin_raw)
    # soft skin weight in photo space: the eroded mask's edge and a guard band against hair ramp in over
    # a few px instead of a hard cut (a hard cut maps to a sawtooth wherever the surface is seen at an
    # angle); the parting keeps the photo up to ~1 px from the hair, and inside the traced brows the
    # polygon replaces the mask (the brows continue under the fringe tips; the hair mask starts there)
    d_hair = dist_to(hair | dark, GUARD_FADE[1] + 1.0)
    d_edge = dist_to(~skin, EDGE_FADE[1] + 1.0)
    skin_w = C.smoothstep(*GUARD_FADE, d_hair) * C.smoothstep(*EDGE_FADE, d_edge)
    skin_w = np.maximum(skin_w, zones['part'] * skin_raw * C.smoothstep(*PART_GUARD, d_hair))
    skin_w = np.maximum(skin_w, zones['brow'])
    skin_w = np.maximum(skin_w, zones['canthi'])
    # the hair/skin junction: where the shell's photo matte is thin (the fringe tips and the part, the temples,
    # the canthus, the cheek beside the side hair) the shell's alpha test cuts it and the head shows instead,
    # so there the head carries the photo itself, the skin and the wisps crossing it (delit like the rest; not
    # the fill and not the scalp's root tint), within JUNCTION_PX of the hair mask's edge on either side
    # (~2.5 mm: no painted hairline far from the shell's own edge when the head turns)
    jz = junction_zone(Lm, hair, skin_raw, C.read_mask('face') > 0.5)
    skin_w_face = skin_w
    skin_w = np.maximum(skin_w, jz)
    idx = np.where(cov)
    Pc, Nc = P[idx], N[idx]
    Dc = Dcl[idx]
    Pcan = hb.F.char_to_canon(Pc) if hb is not None else None
    uvp, dep = C.project(Pc)
    uvp_closed = C.project(Pc + Dc)[0]
    # the upper lids' moving band: the blink morph carries the margin and the skin up to ~4 mm above it
    # down over the eye, so the skin in between spreads 2-5x over the closed lid. Whatever the photo shows
    # there (the lash line's upper half, the pretarsal skin, the crease) is smeared over the closed lid
    # (a pale V, a dark band): texels that spread take the lid skin's own colour (below)
    mvd = np.linalg.norm(Dc, axis=1) * 1000.0                       # mm the texel moves at w = 1
    lid_up = Dc[:, 2] < -1e-6                                        # moves down: upper lid
    ratio_map, N_cl = lid_closed_geometry(P, Dcl, N, cov, np.linalg.norm(Dcl, axis=-1) > 1e-6)
    lid_ratio = ratio_map[idx]
    Ncl = N_cl[idx]
    k_lid = C.smoothstep(*LID_STRETCH, lid_ratio) * lid_up * C.smoothstep(0.02, 0.15, mvd)
    view = C.CAM_CHAR - Pc
    view /= np.linalg.norm(view, axis=1, keepdims=True)
    facing = np.sum(Nc * view, 1)
    inside = (uvp[:, 0] >= 1) & (uvp[:, 0] < C.IMG_W - 1) & (uvp[:, 1] >= 1) & (uvp[:, 1] < C.IMG_H - 1)
    ui = np.clip(uvp[:, 0].astype(int), 0, C.IMG_W - 1)
    vi = np.clip(uvp[:, 1].astype(int), 0, C.IMG_H - 1)
    visible = inside & (dep <= zb[vi, ui] + 0.0016)
    # the lips a little less thick, the eyes a little more open: from here on the photo is read through the user's
    # changes (feature_uv; the head's geometry has the same shapes)
    uvp = feature_uv(uvp, Lm)
    on_skin = inside * C.sample_bilinear(skin_w[..., None], uvp)[:, 0]
    # (not the ears: their own rules decide, the junction is the face's)
    on_skin = np.where(ear_mask[idx], inside * C.sample_bilinear(skin_w_face[..., None], uvp)[:, 0], on_skin)
    # (the eyes' corners curve away from the camera: there the photo counts down to grazing views)
    cz_t = C.sample_bilinear(zones['canthi'][..., None], uvp)[:, 0]
    w_vis = C.smoothstep(FACING_LO + (0.02 - FACING_LO) * cz_t, FACING_HI + (0.15 - FACING_HI) * cz_t, facing) * visible * on_skin
    col = C.sample_bilinear(photo, uvp)
    # deep shadow is not albedo: at the face's periphery and on the neck (shadow of the jaw and the
    # hanging hair), photo skin much darker than the face's typical skin is left to the fill
    # (on a skin-masked blur of the luminance: deep shadow is low-frequency, and per-pixel decisions
    # follow the skin's fine wrinkles into a scalloped edge)
    sk_f = skin_raw.astype(float)
    lum_sm = C.gaussian_blur((photo @ LW) * sk_f, 2.0) / np.maximum(C.gaussian_blur(sk_f, 2.0), 1e-3)
    lum_px = col @ LW
    lum = C.sample_bilinear(lum_sm[..., None], uvp)[:, 0]
    face_ref = np.median(lum_px[(w_vis > 0.8) & (np.hypot(uvp[:, 0] - 580, uvp[:, 1] - 770) < 70)])
    periph = C.smoothstep(85.0, 120.0, np.hypot((uvp[:, 0] - 580) * 1.15, uvp[:, 1] - 760))
    # the visible lower ears are darker than the face for real (they face sideways, half in the hair's
    # shade): their photo pixels are what the ears look like, not the deep shadow this rule guards against
    ear_t = ear_mask[idx]
    periph = periph * (1.0 - ear_t.astype(float))
    rel_px = lum_px / max(face_ref, 1e-3)
    rel = lum / max(face_ref, 1e-3)
    if hb is not None:
        neck = C.smoothstep(-100.0, -118.0, Pcan[:, 1])   # below the jaw: often in shadow
    else:
        neck = np.zeros(len(Pc))
    keep_dark = C.smoothstep(0.55, 0.78, rel_px) * (1 - neck) + C.smoothstep(0.60, 0.84, rel) * neck
    # thin hair strands lying over the skin (the mask counts them as skin): darker than their own
    # neighbourhood. Dropped wherever they are not facial features (eyes, nostrils, lip line)
    lum_img = photo @ LW
    local = C.gaussian_blur(lum_img, 5.0)
    strand_ratio = C.sample_bilinear((lum_img / np.maximum(local, 1e-3))[..., None], uvp)[:, 0]
    strand = C.smoothstep(0.70, 0.90, strand_ratio)
    # grazing views of the jaw, neck and temples smear a few photo px (often their dark silhouette
    # edge) over a wide strip of skin: the fill takes over there
    graze = C.smoothstep(GRAZE[0] + GRAZE_NECK * neck, GRAZE[1] + GRAZE_NECK * neck, facing)
    # ... none of which applies to the brows, the lids (crease, lash lines) and the parting: there,
    # dark is the feature
    jz_t = C.sample_bilinear(jz[..., None], uvp)[:, 0] * (1.0 - ear_t)
    ex = C.sample_bilinear(zones['exempt'][..., None], uvp)[:, 0]
    rule = (1 - periph * (1 - keep_dark)) * (1 - periph * (1 - strand)) * (1 - periph * (1 - graze))
    # (the junction keeps the wisps and the shade at the hair's edge, but not grazing views: seen from the side,
    # those few photo px would smear into a dark streak along the jaw)
    ex_j = jz_t * (1 - periph * (1 - graze))
    w = w_vis * np.maximum(rule + (1.0 - rule) * ex, ex_j)
    ex = np.maximum(ex, ex_j)
    # the fill grows from ordinary skin seen squarely (not from brows or lash lines, nor from grazing views,
    # whose albedo estimate carries the falloff and sheen the model gets least right, nor from the wisps at
    # the hair's edge)
    w_seed = w_vis * rule * (1.0 - periph * (1.0 - C.smoothstep(0.35, 0.6, facing))) * (1.0 - jz_t)
    _dbg = {'w0': w_vis, 'periph': periph, 'keep_dark': keep_dark, 'visible': visible, 'on_skin': on_skin,
            'neck': neck, 'strand': strand, 'graze': graze, 'ex': ex}
    if ear_t.any():
        print(f'[tex] ear texels {int(ear_t.sum())}: in photo {int((inside & ear_t).sum())}, visible {int((visible & ear_t).sum())}, '
              f'on skin {int(((on_skin > 0.5) & ear_t).sum())}, facing>0.1 {int(((facing > FACING_LO) & ear_t).sum())}, '
              f'visible+skin+facing {int((visible & (on_skin > 0.5) & (facing > FACING_LO) & ear_t).sum())}, photo weight>0.1 {int(((w > 0.1) & ear_t).sum())}', flush=True)

    # colour: the photo's fine detail restored (it is resampled twice on its way to the screen, and the
    # environment's lens softens it again), away from hair and mask edges where it would halo
    sharp_mask = np.maximum(C.smoothstep(3.5, 6.0, d_hair) * C.smoothstep(1.5, 3.0, d_edge), zones['brow'])
    col = C.sample_bilinear(photo * sharpen_ratio(photo, sharp_mask)[..., None], uvp)
    # specular glints (luminance far above a local median): flattened only in part, the photo's oily
    # nose-tip / forehead highlight is part of the likeness
    lum_blur = C.gaussian_blur(lum_img, 6.0)
    glint = np.clip((lum_img - lum_blur * 1.10) / (lum_blur * 0.15 + 1e-4), 0, 1)
    gl = C.sample_bilinear(glint[..., None], uvp)[:, 0] * (1.0 - GLINT_KEEP)
    soft = C.sample_bilinear(C.gaussian_blur(photo, 6.0), uvp)
    col = col * (1 - gl[:, None]) + soft * gl[:, None]

    # (the upper lids' moving band: lid_band below, after delighting)

    # --- occlusion inputs (Cycles AO of the assembled head) and the skin's sheen controls
    ao = np.ones((TEX, TEX))
    has_ao = ao_image is not None and Path(ao_image).exists()
    if ao_image is not None and not has_ao:
        C.degraded('skin bake', f'the head AO bake {ao_image} is missing: the skin has no ambient occlusion')
    if has_ao:
        ao = C.read_image(ao_image)[..., 0]
        if ao.shape[0] != TEX:
            k = TEX // ao.shape[0]
            ao = np.repeat(np.repeat(ao, k, 0), k, 1)
        # blur with the cylinder's horizontal wrap (u = 0 and u = 1 are the same place)
        ao = np.clip(_blur_wrap(ao, 4.0, pad=16), 0.0, 1.0)
    # hair cards bake as solid occluders; real strands let light through: at most 60 % darker
    occ = 1.0 - AO_STRENGTH * (1.0 - ao)
    occ_sp = 1.0 - AO_SPEC_PHOTO * (1.0 - ao)
    # the ears sit under the hair cap's rim: the bake makes them near-black, but the photo shows
    # the lower ears lit - keep only a mild occlusion on them
    occ[ear_mask] = 0.75 + 0.25 * occ[ear_mask]
    occ_sp[ear_mask] = 0.75 + 0.25 * occ_sp[ear_mask]
    if has_ao:
        print(f'[tex] ambient occlusion (mean {occ[cov].mean():.3f})', flush=True)
    # share of the sky sheen photo texels keep (lips and brows less), eased across the photo's edge
    lips_poly = np.array(Lm['mouth']['upper_vermilion'] + Lm['mouth']['lower_vermilion'][::-1], float)
    lips_t = point_in_poly(uvp[:, 0], uvp[:, 1], lips_poly) & (facing > 0.2)
    brow_t = C.sample_bilinear(zones['brow'][..., None], uvp)[:, 0]
    # (by darkness, so inside the brows the hairs lose their sheen and the skin between them keeps it: a
    # cut on light skin would need an albedo divided far past the physical range)
    dark_t = 1.0 - C.smoothstep(0.3, 0.7, rel_px)
    kt = np.where(lips_t, SPEC_LIPS, SPEC_PHOTO)
    kt = kt + (SPEC_DARK - kt) * dark_t
    # the nose: its sky sheen is strongest where the photo saw it obliquely, and what is taken out of the photo
    # there leaves an albedo far redder than the photo's (the photo framing adds it back; in profile, with less
    # sheen, the nose read sunburnt): less sky sheen on it (the photo framing renders the same either way)
    tip_ = np.array(Lm['nose']['tip'], float)
    nose_k = np.exp(-(((uvp[:, 0] - tip_[0]) / 40.0) ** 2 + ((uvp[:, 1] - tip_[1] + 12) / 40.0) ** 2)) * (facing > 0.2)
    kt = kt + (NOSE_SPEC - kt) * nose_k * (1.0 - lips_t)
    lid_spec = np.where(uvp[:, 0] < 0.5 * (Lm['eye_R']['inner'][0] + Lm['eye_L']['inner'][0]), LID_SPEC['eye_R'], LID_SPEC['eye_L'])
    kt = kt + (lid_spec - kt) * k_lid            # the lid band takes the lid skin's colour (below), with less sheen
    K = np.ones((TEX, TEX))
    K[idx] = kt
    K = _blur_wrap(K, 1.5)
    # roughness per texel (head_orm.png G): lips a touch glossier than the face, the nose about as matte
    # as the face (its photo highlight is in the albedo), matte neck, temples, jaw sides and brows
    tip = np.array(Lm['nose']['tip'], float)
    nose = np.exp(-(((uvp[:, 0] - tip[0]) / 26.0) ** 2 + ((uvp[:, 1] - tip[1] + 12) / 38.0) ** 2)) * (facing > 0.2)
    r_tex = ROUGH_SKIN - NOSE_ROUGH_DROP * nose
    az_abs = np.zeros(len(idx[0]))
    if hb is not None:
        # the neck is matte (and seen at grazing angles, where a glossy neck mirrors the blue horizon)
        r_tex = r_tex + ROUGH_NECK_ADD * C.smoothstep(-100.0, -125.0, Pcan[:, 1])
        # so are the temples and the jaw's sides (vellus hair, stubble; also seen at grazing angles)
        dS = Pcan - hb.S
        az_abs = np.abs(np.degrees(np.arctan2(dS[:, 0], dS[:, 2])))
        r_tex = np.maximum(r_tex, r_tex + (ROUGH_SIDES - r_tex) * C.smoothstep(52.0, 72.0, az_abs))
        # the jaw's crease and underside, in front of the ears (ROUGH_JAW)
        ny = hb.F.dir_char_to_canon(Nc)[:, 1]
        jy0, jy1, jy2, jy3 = JAW_ROUGH_Y
        jaw_r = (C.smoothstep(*JAW_ROUGH_NY, ny) * C.smoothstep(jy0, jy1, Pcan[:, 1]) * (1.0 - C.smoothstep(jy2, jy3, Pcan[:, 1]))
                 * C.smoothstep(-110.0, -95.0, Pcan[:, 2]))
        jaw_r = jaw_r * np.where(visible, 1.0 - C.smoothstep(*JAW_ROUGH_REL, rel), 1.0)
        r_tex = np.maximum(r_tex, r_tex + (ROUGH_JAW - r_tex) * jaw_r)
    r_tex = r_tex + (ROUGH_BROWS - r_tex) * brow_t
    r_tex = np.where(lips_t, ROUGH_LIPS, r_tex)
    r_tex = r_tex + (LID_ROUGH - r_tex) * k_lid

    # --- delight with the environment's irradiance. The photo holds Kyle's own sheen; three.js adds the
    # sky's sheen on top (image-based specular), so that sheen - as three.js computes it for this
    # texel's normal, view, roughness and specular occlusion - is taken out first, or it shows twice
    # (frosted lips, grey temples and jaw edges at grazing angles)
    gain = np.array(C.SUBJECT_GAIN)
    coef = environment_irradiance_sh() * gain[None, :]   # the subject light
    E = irradiance(coef, Nc)
    lin = C.srgb_to_linear(col)
    pref = [m * gain for m in prefiltered_env(SHEEN_ROUGHS)]
    sheen, T_sc = skin_sheen(Nc, view, r_tex, E, pref, SHEEN_ROUGHS)
    occ_ph = (occ_sp * K)[idx]
    S_occ = SHEEN_SCALE * sheen * occ_ph[:, None]
    # (never more than 85 % of any channel, and scaled as a whole so dark pixels keep their hue)
    s_cap = np.minimum(1.0, 0.85 * np.min(lin / np.maximum(S_occ, 1e-6), axis=1))
    alb = (lin - S_occ * s_cap[:, None]) / (E ** DELIGHT * (1.0 - T_sc)[:, None])
    _dbg['sheen_g'] = S_occ[:, 1] * s_cap
    if debug_dir:
        _dbg.update({'E_r': E[:, 0], 'E_g': E[:, 1], 'E_b': E[:, 2], 'S_r': sheen[:, 0] * SHEEN_SCALE, 'S_g': sheen[:, 1] * SHEEN_SCALE,
                     'S_b': sheen[:, 2] * SHEEN_SCALE, 'T': T_sc})
    capped = (s_cap < 1.0) & (w > 0.5)
    print(f'[tex] sky sheen taken out of the photo: mean {np.mean(S_occ[w > 0.5], 0).round(4)} (linear); capped on '
          f'{capped.sum()} photo texels (lips {(capped & lips_t).sum()}, brows {(capped & (brow_t > 0.5)).sum()})', flush=True)
    # robust scale: the albedo of lit cheek skin should be ~ that of typical skin (keep the
    # photo's absolute level: no rescale, only clamp to physical range)
    # closed-loop web calibration (tools/calibrate.py): photo / browser-capture ratio in photo space
    corr_path = C.SKIN_CORRECTION
    if corr_path.exists():
        cz = np.load(corr_path)
        g = np.asarray(cz['median'], float)
        # the global per-channel gain everywhere; the local residual only in the central face, where the
        # photo is reliable (near hair, hood and shadow the web/photo difference is not albedo) and mild
        local = np.clip(C.sample_bilinear(cz['ratio'], uvp) / g[None, :], 0.88, 1.12)
        alb = alb * g[None, :] * (1.0 + (local - 1.0) * (1.0 - periph)[:, None])
        print(f'[tex] applied web calibration {corr_path.name} (global {np.round(g, 3)}, local +-12 % in the face core)', flush=True)
    alb = np.clip(alb, 0.0, 0.95)
    print(f'[tex] delit; mean E (front) {E[w > 0.5].mean(0) if (w > 0.5).any() else 0} ({time.time() - t0:.1f}s)', flush=True)
    # fine grain for synthesized skin (the fill, the closed lids)
    rng = np.random.default_rng(7)
    grain = (C.value_noise((TEX, TEX), 380, seed=3, octaves=2) - 0.5) * 0.07 + rng.normal(0, 0.012, (TEX, TEX))
    if k_lid.any():
        alb = lid_band(alb, w, idx, k_lid, mvd, lid_up, uvp, uvp_closed, Lm, brow_t, ear_t, E, irradiance(coef, Ncl),
                       T_sc, photo, _dbg, no_seed=jz_t > 0.05)
    if NOSE_RG_MAX > 0:
        alb = nose_chroma(alb, uvp, facing, w, Lm, _dbg)

    # --- assemble + fill
    A = np.zeros((TEX, TEX, 3))
    Wt = np.zeros((TEX, TEX))
    A[idx] = alb
    Wt[idx] = w
    Wt = np.where(cov, _grey_close3(Wt), 0.0)      # one-texel visibility dropouts
    Ws = np.zeros((TEX, TEX))
    Ws[idx] = w_seed
    Ws = np.where(cov, np.minimum(_grey_close3(Ws), Wt), 0.0)
    stats_src = alb[w > 0.7]
    mean_alb = np.median(stats_src, 0) if len(stats_src) else np.array([0.35, 0.18, 0.13])
    print(f'[tex] seen skin albedo median (linear) {mean_alb}, sRGB {C.linear_to_srgb(mean_alb)}', flush=True)
    # the face's sides: the photo's shading toward its side edge goes into the occlusion map (side_shading)
    OX, side_m, texel_mm = np.ones((TEX, TEX)), np.zeros((TEX, TEX)), 0.21
    A_c, A_seed = A, A
    if hb is not None:
        dS = Pcan - hb.S
        az_abs_t = np.abs(np.degrees(np.arctan2(dS[:, 0], dS[:, 2])))
        sy0, sy1, sy2, sy3 = SIDE_Y
        side = C.smoothstep(*SIDE_AZ, az_abs_t) * C.smoothstep(sy0, sy1, Pcan[:, 1]) * \
            (1.0 - C.smoothstep(sy2, sy3, Pcan[:, 1])) * (1.0 - ear_t) * (1.0 - jz_t) * \
            (1.0 - C.sample_bilinear(zones['exempt'][..., None], uvp)[:, 0])
        side_m = np.zeros((TEX, TEX)); side_m[idx] = side
        side_m = _blur_wrap(side_m, 4.0) * cov
        ref_t = (w > 0.8) & (periph < 0.35) & (facing > 0.65) & (ex < 0.3) & ~lips_t & (rel_px > 0.65) & ~ear_t & (brow_t < 0.2)
        ref_m = np.zeros((TEX, TEX)); ref_m[idx] = ref_t
        dP = np.linalg.norm(P[:, 1:] - P[:, :-1], axis=-1)
        texel_mm = float(np.median(dP[cov[:, 1:] & cov[:, :-1]][::7])) * 1000.0
        OX, A_c, A_seed, seam_t = side_shading(A, Wt, ref_m, side_m, texel_mm)
        _dbg['OX'] = OX[idx]
        _dbg['seam_t'] = seam_t[idx]
        print(f'[tex] face sides: shading moved into the occlusion over {SEAM_MM:.0f} mm ({texel_mm:.3f} mm/texel); '
              f'OX at the side edge {np.median(OX[(seam_t > 0.8) & (Wt > 0.5)]) if ((seam_t > 0.8) & (Wt > 0.5)).any() else 1:.2f}', flush=True)
    # only confidently seen texels seed the fill: the low-weight rim is where shadow and stray hair live
    seed = C.smoothstep(0.25, 0.8, Ws)
    filled = push_pull(np.where(seed[..., None] > 0, A_seed, 0.0), seed)
    # the ears' unseen skin takes that side's cheek skin (EAR_FILL_REF), not what the push-pull's coarse levels carried
    # into the atlas band of the ears' islands
    if hb is not None and ear_mask.any():
        dS_ = Pcan - hb.S
        az_e = np.abs(np.degrees(np.arctan2(dS_[:, 0], dS_[:, 2])))
        side_e = np.zeros((TEX, TEX)); side_e[idx] = np.sign(Pcan[:, 0] - hb.S[0])
        As_t = A_seed[idx]
        refs = {}
        for sg_ in (-1.0, 1.0):
            sel = ((~ear_t) & (w > 0.8) & (facing > 0.5) & (np.sign(Pcan[:, 0] - hb.S[0]) == sg_) & (az_e > 30.0)
                   & (az_e < 60.0) & (Pcan[:, 1] > -80.0) & (Pcan[:, 1] < -10.0) & (jz_t < 0.05))
            refs[sg_] = (np.median(As_t[sel], 0) if sel.sum() > 200 else mean_alb) * np.array(EAR_FILL_REF)
        ref_e = np.where((side_e > 0)[..., None], refs[1.0], refs[-1.0])
        near = _blur_wrap(seed * ear_mask, EAR_FILL_PX)
        # (only where the photo camera does not see the ear: what it sees keeps the fill it had, the photo framing's look)
        # (nor where the photo shows its hair over the ear, 3 px in from the hair's edge: the shell covers it there)
        hair_in = C.sample_bilinear(C.gaussian_blur(_erode(hair, 3).astype(float), 1.0)[..., None], uvp)[:, 0]
        ev = np.zeros((TEX, TEX)); ev[idx] = visible * C.smoothstep(0.0, 0.15, facing) * ear_t * (1.0 - hair_in)
        ev = _blur_wrap(ev, 0.5 * EAR_FILL_PX)
        t_e = (1.0 - C.smoothstep(0.03, 0.4, near)) * (1.0 - C.smoothstep(0.1, 0.6, ev)) * ear_mask
        filled = filled * (1.0 - t_e[..., None]) + ref_e * t_e[..., None]
        print(f'[tex] ears\' unseen skin: R {C.linear_to_srgb(refs[-1.0]).round(3)}, L {C.linear_to_srgb(refs[1.0]).round(3)} '
              f'(sRGB) on {int((t_e > 0.5).sum())} texels', flush=True)
    # the fill gets the photo's own skin detail (skin_detail: random patches of the plain cheek skin's fine texture), so
    # it reads as skin where the photo ends, not as a smooth block behind a seam
    det_src = np.zeros((TEX, TEX), bool)
    cheek_d = np.minimum(np.hypot(uvp[:, 0] - 500, uvp[:, 1] - 765), np.hypot(uvp[:, 0] - 660, uvp[:, 1] - 765))
    det_src[idx] = ((cheek_d < DETAIL_CHEEK_PX) & (w > 0.9) & (facing > 0.7) & (ex < 0.1) & ~lips_t & ~ear_t
                    & (jz_t < 0.05) & (rel_px > 0.72) & (rel_px < 1.35) & (k_lid < 0.01))
    D_skin = skin_detail(A, det_src, texel_mm) if DETAIL_KEEP > 0 else np.zeros((TEX, TEX, 3))
    synth = filled * (1.0 + GRAIN_KEEP * grain[..., None]) * np.exp(DETAIL_KEEP * D_skin)
    wbf = np.clip(Wt, 0, 1)
    # the photo fades into the fill over a few texels at its outer edge (hairline, temples, jaw and
    # neck sides): a hard, ragged edge there reads as a seam or a light band in profile. Not inside
    # the face (nostrils, eyes, lips) nor at the brows and the parting
    Pm = np.zeros((TEX, TEX)); Pm[idx] = periph * (1.0 - ex)
    fe = C.smoothstep(0.5, 0.92, _blur_wrap(wbf, EDGE_FEATHER))
    wbf = wbf * (1.0 - Pm * (1.0 - fe))
    wb = wbf[..., None]
    Wt = wbf

    # --- occlusion (glTF occlusion map; three.js has image-based light only: no shadows, no occlusion).
    # It darkens the sky's diffuse light AND its specular sheen. Unseen skin takes it in full (ramped in
    # from the photo's edge, else the edge reads as a light band in profile); photo texels already
    # carry their shading, so they keep it as specular occlusion only (no sky sheen under the hair and
    # the hood rim) and their albedo is divided by it (diffuse unchanged at the photo framing)
    wb_s = np.clip(_blur_wrap(wbf, 3.0), 0.0, 1.0) * (wbf > 0.02) + wbf * (wbf <= 0.02)
    ramp = np.clip(1.0 - 1.6 * _blur_wrap(wbf, FILL_AO_RAMP), 0.0, 1.0) * (1.0 - wbf)
    occ_d = 1.0 - ramp * (1.0 - occ)                                   # on the fill's diffuse
    occ_s = occ * (1.0 - wb_s) + occ_sp * K * wb_s                     # shipped (diffuse + sheen)
    # the face's sides (side_shading): the photo texels' shading toward their side edge goes into the map (OX;
    # their albedo is divided by it); side_continuation carries it on into the fill below
    occ_s = occ_s * (OX * wb_s + (1.0 - wb_s))
    if hb is not None:
        is_ear = ear_t
        # the neck's sides and back (below the jaw, never seen in the photo) sit in the shadow of the
        # jaw, hair and hood; the IBL has no occlusion there, so shade the synthesized skin a little
        below = C.smoothstep(-95.0, -125.0, Pcan[:, 1]) * (1.0 - np.clip(Wt[idx] * 2.0, 0, 1))
        below[is_ear] = 0.0
        occ_d[idx] *= 1.0 - 0.24 * below
        occ_s[idx] *= 1.0 - 0.24 * below
    # where the photo shows skin in shadow that the fill took over (the neck under the hood rim and the
    # jaw, the face's sides under the hanging hair: deep shadow is not albedo, grazing views are not
    # reliable albedo), the shadow goes into the occlusion instead: the photo framing keeps it, and it
    # stays put when the head turns
    # (texels left to the fill as deep shadow, or as grazing views that are darker than the fill)
    # (the photo's skin up to its edge: the guard band against hair matters for colour, not for shadow)
    on_raw = inside * C.sample_bilinear((skin & ~hair).astype(float)[..., None], uvp)[:, 0]
    s_w = visible * on_raw * C.smoothstep(0.12, 0.30, facing) * periph * (1.0 - keep_dark * graze) * (1.0 - ex)
    # (and the neck the camera sees where the photo shows the hood's shadow or the tee's collar instead:
    # the mesh's neck is a little wider than Kyle's there, and that strip is in the hood's shade)
    off_skin = inside * (1.0 - C.sample_bilinear(skin_raw.astype(float)[..., None], uvp)[:, 0])
    s_w = np.maximum(s_w, visible * off_skin * neck * C.smoothstep(0.03, 0.15, facing) * (1.0 - ear_t))
    # (occlusion rho with photo = rho * (fill albedo x E x (1 - T) + sheen): the render at the photo framing)
    r = np.clip((lin @ LW) / np.maximum((synth[idx] * E * (1.0 - T_sc)[:, None] + SHEEN_SCALE * sheen) @ LW, 1e-5), 0.25, 1.0)
    # smoothed in photo space (shadows are smooth in the image) and carried a few px past the last
    # reliable photo pixel (the guard band against the hood and the hair, the silhouette), then
    # read back by every texel the camera sees there
    xi = np.clip(uvp[:, 0].astype(int), 0, C.IMG_W - 1)
    yi = np.clip(uvp[:, 1].astype(int), 0, C.IMG_H - 1)
    vis_t = visible & (facing > 0.05)
    cnt = np.zeros((C.IMG_H, C.IMG_W)); ssum = np.zeros_like(cnt); rsum = np.zeros_like(cnt)
    np.add.at(cnt, (yi[vis_t], xi[vis_t]), 1.0)
    np.add.at(ssum, (yi[vis_t], xi[vis_t]), s_w[vis_t])
    np.add.at(rsum, (yi[vis_t], xi[vis_t]), (s_w * r)[vis_t])
    s_px = ssum / np.maximum(cnt, 1.0)
    r_px = rsum / np.maximum(ssum, 1e-6)
    sb_px = C.gaussian_blur(s_px, 4.0)
    rb_px = C.gaussian_blur(s_px * r_px, 4.0) / np.maximum(sb_px, 1e-6)
    sb_px = np.clip(sb_px * 2.5, 0.0, 1.0) * (sb_px > 1e-4)
    S = np.zeros((TEX, TEX)); Rm = np.ones((TEX, TEX))
    # (every camera-facing texel there, seen or not: on the neck's ribs at grazing angles the z-test
    # alternates rib by rib, and gating by it striped the shadow)
    S[idx] = C.sample_bilinear(sb_px[..., None], uvp)[:, 0] * inside * C.smoothstep(0.0, 0.1, facing)
    Rm[idx] = np.clip(C.sample_bilinear(rb_px[..., None], uvp)[:, 0], 0.25, 1.0)
    Sb = _blur_wrap(S, 2.0)
    Rb = _blur_wrap(S * Rm, 2.0) / np.maximum(Sb, 1e-6)
    # (texels the photo camera sees obliquely: one photo row spans several mm of skin there, and the shadow came out as
    # bands and blocks across the cheeks' sides and below the ears in profile: smoothed over SEAM_SMOOTH_MM there)
    # (the head's texels only: the ears' islands sit ~18 texels below the neck's last row in the atlas)
    gz = np.ones((TEX, TEX))
    gz[idx] = 1.0 - C.smoothstep(*SHADOW_GRAZE, facing)
    head_t = cov & ~ear_mask
    gz = np.clip(_blur_wrap(gz, 4.0), 0.0, 1.0) * head_t
    sg = SEAM_SMOOTH_MM / texel_mm
    Sb_s = _extend_smooth(S, head_t.astype(float), sg, Sb)
    Rb_s = _extend_smooth(S * Rm, head_t.astype(float), sg, Sb * Rb) / np.maximum(Sb_s, 1e-6)
    Sb = Sb + (Sb_s - Sb) * gz
    Rb = Rb + (np.where(Sb_s > 1e-4, Rb_s, Rb) - Rb) * gz
    Sb = np.clip(Sb, 0.0, 1.0) * (Sb > 1e-4)
    # (the photo decides the shading where it sees the surface: darker than the occluded fill in deep
    # shadow, lighter where the AO of the solid hair cards and the jaw overstates it)
    occ_d = occ_d * (1.0 - Sb) + Rb * Sb
    occ_s = occ_s * (1.0 - Sb) + Rb * Sb
    if side_m.any():
        cam_vis = np.zeros((TEX, TEX))
        cam_vis[idx] = visible * C.smoothstep(*SIDE_CAM_FACING, facing)
        cam_vis = np.clip(_blur_wrap(cam_vis, 2.0), 0.0, 1.0)
        cont_m, occ_far = side_m, occ
        if CONT_ALL and hb is not None:
            # (over the whole head, not the ears; the far field: the AO, and the neck's shade below the jaw, smoothed)
            head_f = (cov & ~ear_mask).astype(float)
            cont_m = head_f
            bl = np.zeros((TEX, TEX)); bl[idx] = C.smoothstep(-95.0, -125.0, Pcan[:, 1]) * (1.0 - ear_t)
            far = occ * (1.0 - 0.24 * bl)
            sgf = CONT_FAR_MM / texel_mm
            occ_far = np.where(head_f > 0, _blur_wrap(far * head_f, sgf) / np.maximum(_blur_wrap(head_f, sgf), 1e-6), occ)
        occ_d, occ_s = side_continuation(occ_d, occ_s, occ_far, OX, wbf, Sb, cont_m, texel_mm, cam_vis)
    _dbg['shadow_w'] = s_w
    _dbg['shadow_r'] = r
    _dbg['Sb'] = Sb[idx]
    _dbg['Rb'] = Rb[idx]
    _dbg['occ_d'] = occ_d[idx]
    target = A_c * wb + synth * (1.0 - wb) * occ_d[..., None]
    occ_s = np.maximum(occ_s, np.maximum(target.max(-1) / 0.95, 0.3))   # keep the albedo physical
    occ_s = np.where(cov, occ_s, 1.0)
    out = target / occ_s[..., None]
    occ_map = occ_s
    print(f'[tex] occlusion map mean {occ_s[cov].mean():.3f} (photo texels: sheen only)', flush=True)

    # --- scalp tint above the hairline (canonical frame via the head builder's frames)
    scalp_t = np.zeros(len(idx[0]))
    if hb is not None:
        d = Pcan - hb.S
        az = np.degrees(np.arctan2(d[:, 0], d[:, 2]))
        a = np.abs(az)
        # hairline height (canonical mm) by azimuth; over the temples and above the ears it comes down
        # to the ear top (sideburns), all under the hair; a little noise so it is not a ruled line
        hairline = np.interp(a, [0, 30, 48, 60, 72, 85, 100, 125, 150, 180], [64, 60, 50, 30, 6, -6, -9, -42, -62, -70])
        hn = (C.value_noise((TEX, TEX), 48, seed=11, octaves=2)[idx] - 0.5) * 6.0
        scalp = C.smoothstep(-5.0, 5.0, Pcan[:, 1] - hairline + hn)
        # never on skin the photo shows (faded in over a few mm from its edge), never on the ears
        gate = np.clip(1.0 - 2.0 * _blur_wrap(wbf, 5.0), 0.0, 1.0)[idx] * (1.0 - wbf[idx])
        scalp = scalp * gate
        is_ear = ear_t
        scalp[is_ear] = 0.0
        scalp_t = scalp
        # matte roots under the hair: little sky sheen (on a near-black albedo it reads grey-green). The
        # occlusion map cuts the sheen; the roots' colour is divided by the same cut, so their diffuse
        # stays root colour x AO (and the skin's share of a partly tinted texel keeps its brightness)
        cut = 1.0 - SCALP_SHEEN_CUT * scalp
        occ_map[idx] = occ_map[idx] * cut
        root = C.srgb_to_linear(np.array(SCALP_ROOT_SRGB))
        o = out[idx]
        o = (o * (1 - scalp[:, None]) + root[None, :] * (0.9 + 0.2 * rng.random((len(o), 1))) * scalp[:, None]) / cut[:, None]
        out[idx] = o
        # lid margins: texels whose surface point lies inside an eye opening -> wet pink margin
        for side, name in ((1, 'fissure_L'), (-1, 'fissure_R')):
            ec = hb.H.eye_center(side)
            loop = hb.V[hb.chains[name]]
            # inside test in the eye's angular frame
            def ang(p):
                r_ = p - ec
                return np.stack([np.arctan2(r_[:, 0], r_[:, 2]), np.arctan2(r_[:, 1], np.hypot(r_[:, 0], r_[:, 2]))], -1)
            la = ang(loop)
            pa = ang(Pcan)
            near = np.linalg.norm(Pcan - ec, axis=1) < 14.5
            inn = near & point_in_poly(pa[:, 0], pa[:, 1], la)
            # upper margin = lash line (dark); lower margin = thin wet pink-tan line
            upper = pa[:, 1] > np.interp(pa[:, 0], np.sort(la[:, 0]), la[np.argsort(la[:, 0]), 1] * 0 + la[:, 1].mean())
            lash = C.srgb_to_linear(np.array([0.16, 0.10, 0.10]))
            wet = C.srgb_to_linear(np.array([0.30, 0.18, 0.17]))   # faces the zenith: kept dark
            # the corners (caruncle medially, conjunctival fold laterally) read as dark pink tissue
            lo_a, hi_a = la[:, 0].min(), la[:, 0].max()
            span = max(hi_a - lo_a, 1e-6)
            corner = inn & ((pa[:, 0] - lo_a < 0.13 * span) | (hi_a - pa[:, 0] < 0.13 * span))
            tissue = C.srgb_to_linear(np.array([0.36, 0.19, 0.19]))
            # (the outer corner, where the upper lashes converge on the canthus, is dark in the photo: L ~20-40)
            lateral = (pa[:, 0] > hi_a - 0.13 * span) if side > 0 else (pa[:, 0] < lo_a + 0.13 * span)
            o = out[idx]
            o[inn & upper] = lash
            o[inn & ~upper] = wet
            o[corner] = tissue
            o[corner & lateral] = C.srgb_to_linear(np.array(MARGIN_OUTER_SRGB))
            out[idx] = o

    srgb = C.linear_to_srgb(np.clip(out, 0, 0.95))
    # dilate into empty texels (mip/bilinear padding): push-pull result already covers all
    if save:
        C.save_image(OUT_NAME, srgb)
        print(f'[tex] wrote textures/{OUT_NAME} ({time.time() - t0:.1f}s)', flush=True)
        # roughness (glTF ORM: G = roughness): per texel as above (r_tex), matte scalp under the hair
        R = np.full((TEX, TEX), ROUGH_SKIN)
        r = r_tex + (ROUGH_SCALP - r_tex) * scalp_t
        R[idx] = r
        R = C.gaussian_blur(R, 2.0)
        orm = np.dstack([np.ones_like(R), R, np.zeros_like(R)])
        if occ_map is not None:
            orm[..., 0] = C.gaussian_blur(occ_map, 1.0)      # glTF ORM: R = occlusion
        C.save_image('head_orm.png', orm[::2, ::2])
        print('[tex] wrote textures/head_orm.png (R occlusion, G roughness)', flush=True)
    if debug_dir:
        dbg = Path(debug_dir)
        dbg.mkdir(parents=True, exist_ok=True)
        C.save_png(dbg / 'weight.png', Wt)
        C.save_png(dbg / 'seen_raw.png', C.linear_to_srgb(np.clip(A, 0, 1)))
        C.save_png(dbg / 'synth.png', C.linear_to_srgb(np.clip(synth, 0, 1)))
        C.save_png(dbg / 'target.png', C.linear_to_srgb(np.clip(target, 0, 1)))
        C.save_png(dbg / 'occ_d.png', occ_d)
        C.save_png(dbg / 'occ_s.png', occ_s)
        C.save_png(dbg / 'ramp.png', ramp)
        C.save_png(dbg / 'skin_w_photo.png', skin_w)
        C.save_png(dbg / 'exempt_photo.png', zones['exempt'])
        np.savez_compressed(dbg / 'texels.npz', iy=idx[0].astype(np.int16), ix=idx[1].astype(np.int16),
                            uvp=uvp.astype(np.float32), facing=facing.astype(np.float32), w=w.astype(np.float32),
                            uvp_closed=uvp_closed.astype(np.float32), Dc=Dc.astype(np.float32),
                            P=Pc.astype(np.float32), alb=alb.astype(np.float32), col=col.astype(np.float32),
                            Pcan=(Pcan if Pcan is not None else Pc).astype(np.float32),
                            N=Nc.astype(np.float32), V=view.astype(np.float32),
                            **{k: np.asarray(v, np.float32) for k, v in _dbg.items()})
    return srgb


if __name__ == '__main__':
    import head as HD
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    hb = HD.HeadBuilder().run()
    bake(hb, debug_dir=argv[0] if argv else None)
