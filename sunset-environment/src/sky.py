"""Pink-lavender afterglow sky: dome texture, lighting world and dome object.

The sky is synthesised from the clean sky pixels of the user's reference photo
(the person and hills are masked out and never sampled; the thin street-light
pole and arm are bridged from the sky around them; the clean pixels are cached
in textures/sky_photo_exemplar.png) and extended to the full dome with
physically motivated re-projections of a cloud layer:

* The photo is treated as a view of a horizontal cloud deck (lens: azimuth
  (x-543)/2611 rad, elevation (760-y)/2611 rad).  Its slow colour gradient is
  divided out, leaving a "cloud residual" (ratio to the local mean colour).
* Below ~34 deg, exemplar variants scale the deck about the nadir (content
  moves up/down in elevation with the correct foreshortening: flatter and
  denser toward the horizon) plus a mild angular zoom, with the vertical /
  horizontal magnification ratio capped (ANISO_MAX) and anisotropic
  anti-aliased sampling, so lifted content does not smear into vertical
  streaks.  Above ~19 deg, the photo's upper rows (its large soft lavender
  masses) are re-centred at the target elevation with a true-angle zoom.
* The 180-degree band (elevation 1.2..86 deg) is image-quilted from those
  variants: FFT-matched overlapping patches (colour + streak-orientation
  channels), minimum-error seams with a low-frequency step correction along
  each cut, photo-source reuse and salience penalties (no repeated motif up
  high), and a final pass that cancels any straight column/row-aligned steps.
  The photo itself is used as a matching guide where patches overlap it and
  is then cross-faded back in at its true place (again with the edge step
  removed), so the main view shows the real clouds.
* A smooth large-scale field painted on the cloud deck varies the coral-lit /
  lavender balance and cloud contrast at 10..30 deg scales (off on the photo).
* Near the horizon the clouds fade into the peach-pink glow; upward the fine
  texture softens and the clouds converge to one lavender-violet zenith.
  Within ~11 deg of the azimuth folds (+-90 deg) the clouds are smoothed along
  azimuth so the mirrored mapping shows no crease or chevrons.
* The colour gradient by elevation is the photo's own (extrapolated toward a
  darker lavender zenith and a brighter peach horizon); every row's mean is
  normalised to it (on the photo itself where it exists, so the real clouds
  keep their exact colours).  Values are display-referred for DISPLAY_TRANSFORM:
  'Standard' (default; the product's display lock, three.js NoToneMapping) puts
  the photo's sRGB colours straight into the texels; 'Khronos PBR Neutral'
  pre-compensates them for that tone curve.

sky_dome.png mapping (4096x2048): azimuth az (0 = +Y, positive toward +X),
elevation el.  u = 0.5 + az/pi for |az| <= pi/2, mirrored beyond
(az' = sign(az)*(pi-|az|)); v = (el - ELMIN)/(pi/2 - ELMIN), ELMIN = -12 deg,
clamped to 0 below.  Image row 0 is the zenith.
sky_equirect.png (2048x1024): Blender equirect of the same sky, u = 0.25 +
az/(2 pi), v = 0.5 + el/pi, dark warm ground below the horizon.

Standalone previews:
  Blender -b --factory-startup --python sky.py -- --preview <outdir> [--force]
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

_SRC = str(Path(__file__).resolve().parent)   # this folder (no absolute path: copies stay self-contained)
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
import common as C  # noqa: E402

try:
    import bpy  # noqa: F401
except ImportError:  # pragma: no cover
    bpy = None

# ----------------------------------------------------------------- constants
DOME_NAME = 'sky_dome.png'
EQUIRECT_NAME = 'sky_equirect.png'
EXEMPLAR_NAME = 'sky_photo_exemplar.png'
INFO_NAME = 'sky_info.json'
DOME_OBJECT_NAME = 'Lavender sunset sky dome'
WORLD_NAME = 'Lavender dusk sky'

DOME_W, DOME_H = 4096, 2048
EQ_W, EQ_H = 2048, 1024
ELMIN_DEG = -12.0
ELMIN = math.radians(ELMIN_DEG)
DA = math.pi / DOME_W                    # azimuth (rad) per dome column
DE = (math.pi / 2 - ELMIN) / DOME_H      # elevation (rad) per dome row

REF_PHOTO = Path('/private/tmp/claude-501/-Users-kylesalgado--claude-spares-spare-Wy7Ssj/'
                 '52ade3ad-e4aa-4755-a015-7a0571f7a037/scratchpad/ref.png')
PHOTO_F, PHOTO_CX, PHOTO_HY = 2611.0, 543.0, 760.0   # px/rad, centre column, horizon row
PHOTO_ROWS = 620                                      # rows kept for the exemplar

SEED = 20251127

# Display transform the texture is authored for.  'Standard' (plain sRGB, three.js
# NoToneMapping) is what build_scene.py and web/main.js lock the product to: the
# texture then holds the photo's display colours as-is.  'Khronos PBR Neutral'
# pre-compensates the texels for that tone curve instead (regenerate with
# generate_textures(force=True) after changing this).
DISPLAY_TRANSFORM = 'Standard'

# Default numbers, refreshed from textures/sky_info.json after generation.
SKY_INFO = {
    'elmin_deg': ELMIN_DEG,
    'mapping': ('sky_dome.png: u = 0.5 + az/pi for |az| <= pi/2, mirrored azimuth '
                "az' = sign(az)*(pi-|az|) beyond; v = (el - ELMIN)/(pi/2 - ELMIN), ELMIN = -12 deg, "
                'clamped to 0 below; az = 0 is +Y (main view), positive toward +X; image row 0 = zenith. '
                'sky_equirect.png: Blender equirect, u = 0.25 + az/(2 pi), v = 0.5 + el/pi.'),
    'horizon_display_srgb': (228, 150, 162),
    'zenith_display_srgb': (139, 116, 176),
    'horizon_texture_srgb': (234, 159, 170),
    'zenith_texture_srgb': (149, 127, 182),
    'pbr_neutral_compensated': DISPLAY_TRANSFORM == 'Khronos PBR Neutral',
    'display_transform': DISPLAY_TRANSFORM,
}


# ------------------------------------------------------------ colour helpers
def pbr_neutral(c):
    """Khronos PBR Neutral tone mapping (linear in, linear out), last axis RGB."""
    c = np.asarray(c, dtype=np.float64)
    x = c.min(-1, keepdims=True)
    offset = np.where(x < 0.08, x - 6.25 * x * x, 0.04)
    c = c - offset
    peak = c.max(-1, keepdims=True)
    start = 0.76
    d = 1.0 - start
    new_peak = 1.0 - d * d / (peak + d - start)
    g = 1.0 - 1.0 / (0.15 * (peak - new_peak) + 1.0)
    comp = c * (new_peak / np.maximum(peak, 1e-9)) * (1 - g) + new_peak * g
    return np.where(peak < start, c, comp)


def pbr_neutral_inverse(y):
    """Exact inverse of :func:`pbr_neutral` (for outputs it can produce)."""
    y = np.asarray(y, dtype=np.float64)
    start = 0.76
    d = 1.0 - start
    new_peak = np.clip(y.max(-1, keepdims=True), 0.0, 0.985)
    p = d * d / (1.0 - new_peak) - d + start
    g = 1.0 - 1.0 / (0.15 * (p - new_peak) + 1.0)
    scaled = (y - new_peak * g) / np.maximum(1 - g, 1e-9)
    c_comp = scaled * p / np.maximum(new_peak, 1e-9)
    c = np.where(new_peak < start, y, c_comp)
    m = np.clip(c.min(-1, keepdims=True), 0.0, None)
    offset = np.where(m < 0.04, np.sqrt(m / 6.25) - m, 0.04)
    return c + offset


def _neutral(transform):
    return (transform or DISPLAY_TRANSFORM) == 'Khronos PBR Neutral'


def display_to_texture(disp_lin, transform=None):
    """Display-referred linear colour -> sRGB-encoded texture value (0..1)
    for the given view transform (default DISPLAY_TRANSFORM)."""
    if _neutral(transform):
        return C.linear_to_srgb(np.clip(pbr_neutral_inverse(disp_lin), 0.0, 1.0))
    return C.linear_to_srgb(np.clip(disp_lin, 0.0, 1.0))


def texture_to_display(tex_srgb, transform=None):
    """sRGB texel -> displayed sRGB value under the given view transform."""
    if _neutral(transform):
        return C.linear_to_srgb(np.clip(pbr_neutral(C.srgb_to_linear(tex_srgb)), 0, 1))
    return np.clip(np.asarray(tex_srgb, dtype=np.float64), 0, 1)


# ---------------------------------------------------------------- dome grid
def dome_row_elev(rows):
    v = 1.0 - (np.asarray(rows, dtype=np.float64) + 0.5) / DOME_H
    return ELMIN + v * (math.pi / 2 - ELMIN)


def dome_col_az(cols):
    u = (np.asarray(cols, dtype=np.float64) + 0.5) / DOME_W
    return (u - 0.5) * math.pi


def elev_to_dome_row(el):
    return (1.0 - (np.asarray(el, dtype=np.float64) - ELMIN) / (math.pi / 2 - ELMIN)) * DOME_H - 0.5


# ------------------------------------------------------------ small kernels
def _gauss1d(sigma):
    r = max(1, int(math.ceil(3 * sigma)))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    return k / k.sum()


def _blur_axis(a, sigma, axis):
    if sigma <= 0:
        return a
    k = _gauss1d(sigma)
    r = len(k) // 2
    a = np.moveaxis(a, axis, 0)
    pad = np.concatenate([a[:1].repeat(r, 0), a, a[-1:].repeat(r, 0)], 0)
    out = np.zeros_like(a)
    for i, w in enumerate(k):
        out += w * pad[i:i + a.shape[0]]
    return np.moveaxis(out, 0, axis)


def _blur(a, sigma_y, sigma_x=None):
    sigma_x = sigma_y if sigma_x is None else sigma_x
    return _blur_axis(_blur_axis(a, sigma_y, 0), sigma_x, 1)


def _norm_blur(a, w, sigma_y, sigma_x=None):
    """Normalised (mask-weighted) Gaussian blur."""
    w = w.astype(np.float64)
    if a.ndim == 3:
        num = _blur(a * w[..., None], sigma_y, sigma_x)
        den = _blur(w, sigma_y, sigma_x)[..., None]
    else:
        num = _blur(a * w, sigma_y, sigma_x)
        den = _blur(w, sigma_y, sigma_x)
    return num / np.maximum(den, 1e-6)


def _bilinear(img, x, y):
    """Sample img (H, W[, C]) at float pixel coords (x right, y down; centres at ints)."""
    h, w = img.shape[:2]
    x = np.clip(x, 0, w - 1.000001)
    y = np.clip(y, 0, h - 1.000001)
    x0 = np.floor(x).astype(np.int64); y0 = np.floor(y).astype(np.int64)
    fx = x - x0; fy = y - y0
    if img.ndim == 3:
        fx = fx[..., None]; fy = fy[..., None]
    a = img[y0, x0]; b = img[y0, x0 + 1]; c = img[y0 + 1, x0]; d = img[y0 + 1, x0 + 1]
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


def _smoothstep(e0, e1, x):
    t = np.clip((np.asarray(x, dtype=np.float64) - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


# -------------------------------------------------------- photo -> exemplar
def _street_light_mask(h, w):
    """Street-light pole and arm in the photo (measured: pole x 1027..1035 from
    row 528 down, arm from (1036, 535) up to (1084, 521)), with a halo margin."""
    yy, xx = np.mgrid[0:h, 0:w]
    pole = (xx >= 1022) & (xx <= 1041) & (yy >= 522)
    yc = 535.5 - (14.0 / 48.0) * (xx - 1036.0)
    arm = (xx >= 1024) & (np.abs(yy - yc) <= 7.5)
    return pole | arm


def _inpaint_street_light(a, hole, rng):
    """Fill the thin pole/arm holes from the surrounding sky.

    The arm (near-horizontal) is bridged column-wise, the pole (vertical)
    row-wise, both by linear interpolation between the nearest clean pixels;
    photo-like grain (matched to the local high-pass level) is added back.
    """
    a = a.copy()
    h, w = hole.shape
    filled = ~hole
    # arm first: vertical interpolation inside each column, skipping the pole columns
    for x in range(w):
        col = hole[:, x]
        if not col.any() or 1022 <= x <= 1041:
            continue
        idx = np.nonzero(col)[0]
        y0, y1 = int(idx.min()) - 1, int(idx.max()) + 1
        if y0 < 0 or y1 >= h:
            continue
        t = (np.arange(y0 + 1, y1) - y0) / (y1 - y0)
        a[y0 + 1:y1, x] = a[y0, x][None] * (1 - t[:, None]) + a[y1, x][None] * t[:, None]
        filled[y0 + 1:y1, x] = True
    # pole: horizontal interpolation in each row
    for y in range(h):
        row = hole[y] & ~filled[y]
        if not row.any():
            continue
        idx = np.nonzero(row)[0]
        x0, x1 = int(idx.min()) - 1, int(idx.max()) + 1
        x1 = min(x1, w - 1)
        t = (np.arange(x0 + 1, x1) - x0) / max(x1 - x0, 1)
        a[y, x0 + 1:x1] = a[y, x0][None] * (1 - t[:, None]) + a[y, x1][None] * t[:, None]
    # grain: the photo's own high-pass level around the holes
    hp = a - _blur(a, 1.2)
    ring = _blur(hole.astype(np.float64), 6.0) > 0.02
    sd = float(np.sqrt(np.mean(hp[ring & ~hole] ** 2))) if (ring & ~hole).any() else 0.0
    n = _blur(rng.standard_normal((h, w, 1)), 0.7)
    n /= n.std() + 1e-9
    a = np.where(hole[..., None], a + 0.8 * sd * n, a)
    return np.clip(a, 0.0, 1.0)


def _extract_exemplar(photo_rgb: np.ndarray):
    """Clean sky pixels of the reference photo + validity mask.

    Full width only above row 440 (the hair starts ~452); below that only the
    side strips x<320 and x>810, down to the hill line.  The thin street-light
    pole and arm are bridged from the sky around them (no rectangular cut-out).
    Invalid pixels are zeroed so no person/ground pixel is stored.
    """
    a = photo_rgb[:PHOTO_ROWS, :, :3].astype(np.float64)
    h, w = a.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    hole = _street_light_mask(h, w) & (yy < 600)
    a = _inpaint_street_light(a, hole, np.random.default_rng(SEED + 7))
    luma = a @ np.array([0.2126, 0.7152, 0.0722])
    side = (xx < 320) | (xx > 810)
    skyish = (luma > 0.47) & side
    valid = np.zeros((h, w), bool)
    valid[:440] = True
    # below row 440: keep only the run of sky-like pixels contiguous with row 440, minus a margin
    margin = 7
    for x in range(w):
        if not side[440, x]:
            continue
        col = skyish[440:, x]
        stop = int(np.argmin(col)) if not col.all() else len(col)
        stop = max(0, stop - margin)
        valid[440:440 + stop, x] = True
    # keep a margin from the hair strip and the pole horizontally
    v2 = valid.copy()
    for dx in range(1, 6):
        v2[440:, dx:] &= valid[440:, :-dx]
        v2[440:, :-dx] &= valid[440:, dx:]
    valid = v2
    rgb = np.where(valid[..., None], a, 0.0)
    return rgb, valid


def load_exemplar():
    """(rgb sRGB float (H,W,3), valid bool (H,W)); builds textures/sky_photo_exemplar.png once."""
    path = C.tex_path(EXEMPLAR_NAME)
    if path.exists():
        a = C.read_image(path)
        return a[..., :3].astype(np.float64), a[..., 3] > 0.5
    if not REF_PHOTO.exists():
        raise FileNotFoundError(f'need {path} or the reference photo {REF_PHOTO}')
    photo = C.read_image(REF_PHOTO)
    rgb, valid = _extract_exemplar(photo)
    C.save_image(EXEMPLAR_NAME, np.concatenate([rgb, valid[..., None].astype(np.float64)], -1))
    # return the 8-bit cached values, so a cold build is identical to a warm one
    a = C.read_image(path)
    return a[..., :3].astype(np.float64), a[..., 3] > 0.5


def photo_statistics(rgb, valid):
    """Split the photo sky into a smooth colour field and a cloud residual.

    Returns dict with:
      lin      display-linear photo
      colfac   (W,) smooth horizontal brightness factor (mean 1)
      prof     (H, 3) smoothed row-mean colour (display linear) after colfac removal
      resid    (H, W, 3) lin / (prof * colfac)
    """
    lin = C.srgb_to_linear(rgb)
    h, w = valid.shape
    lum = lin @ np.array([0.2126, 0.7152, 0.0722])
    top = valid[:440]
    colmean = (lum[:440] * top).sum(0) / np.maximum(top.sum(0), 1)
    xs = (np.arange(w) - PHOTO_CX) / PHOTO_F
    coef = np.polyfit(xs, colmean, 2)
    colfac = np.polyval(coef, xs)
    colfac /= colfac.mean()
    flat = lin / colfac[None, :, None]
    wsum = valid.sum(1).astype(np.float64)
    rowmean = (flat * valid[..., None]).sum(1) / np.maximum(wsum, 1)[:, None]
    # smooth the profile along elevation (normalised by available pixels)
    wt = np.minimum(wsum / 200.0, 1.0)
    prof = _norm_blur(rowmean[:, None, :], wt[:, None], 22, 0)[:, 0, :]
    resid = lin / (prof[:, None, :] * colfac[None, :, None])
    resid = np.where(valid[..., None], resid, 1.0)
    return {'lin': lin, 'colfac': colfac, 'prof': prof, 'resid': resid, 'valid': valid,
            'prof_el': (PHOTO_HY - np.arange(h)) / PHOTO_F}


# ------------------------------------------------------------- variants
def _photo_pyramid(resid, valid, levels=3):
    """Box pyramid of the residual (valid-weighted) and of the validity fraction."""
    pyr = [(resid.astype(np.float32), valid.astype(np.float32))]
    r, v = resid, valid.astype(np.float64)
    for _ in range(1, levels):
        h, w = (r.shape[0] // 2) * 2, (r.shape[1] // 2) * 2
        rv = (r[:h, :w] * v[:h, :w, None])
        rs = rv[0::2, 0::2] + rv[1::2, 0::2] + rv[0::2, 1::2] + rv[1::2, 1::2]
        vs = v[:h:2, :w:2] + v[1:h:2, :w:2] + v[:h:2, 1:w:2] + v[1:h:2, 1:w:2]
        r = rs / np.maximum(vs, 1e-6)[..., None]
        r = np.where(vs[..., None] > 0, r, 1.0)
        v = vs / 4.0
        pyr.append((r.astype(np.float32), v.astype(np.float32)))
    return pyr


EL_SC = math.radians(11.5)        # elevation of the centre of the photo's sky
ANISO_MAX = 1.2                   # max vertical/horizontal magnification of re-projected photo
PHOTO_HALF_AZ = (PHOTO_CX - 1.5) / PHOTO_F


def _lower_specs():
    """Physical re-projections: the cloud deck scaled by k about the nadir, plus a mild zoom."""
    specs = []
    for k in np.geomspace(0.30, 7.0, 26):
        m_az = k ** -0.5
        m_el = k ** -0.5 if k < 1 else k ** 0.35
        specs.append(('deck', float(k), float(m_az), float(m_el), False))
    return specs


def _upper_specs():
    """Photo rows re-centred at the band, true-angle zoom g, vertical un-foreshortening q."""
    specs = []
    # only the photo's upper rows (large soft lavender masses, coral ribbons):
    # its dense low-elevation streak texture reads as choppy "waves" when lifted
    for el_src in np.arange(12.2, 16.35, 0.3):
        specs.append(('high', math.radians(el_src), 0.0, 0.0, False))
    return specs


def _upper_gq(el_b):
    g = 1.0 + 0.6 * float(_smoothstep(math.radians(20), math.radians(80), el_b))
    # partial vertical un-foreshortening, capped: the photo has no vertical detail
    # to spare, and stronger stretch smears into vertical brush strokes
    q = float(np.clip(0.42 * math.sin(el_b) / math.sin(math.radians(12)), 1.0, 1.6))
    return g, q


def _variant_map(spec, el_t, az_t, el_b):
    """Band-space (az_t, el_t) -> photo pixel coords for one variant spec."""
    kind, a, b, c, flip = spec
    if kind == 'deck':
        k, m_az, m_el = a, b, c
        el_c = math.atan(math.tan(EL_SC) / k)
        # cap the vertical/horizontal magnification ratio: lifting the deck (k < 1)
        # un-foreshortens it, but the photo has no vertical detail to spare and
        # strong vertical stretch smears into vertical brush strokes
        d_s = k / math.cos(el_b) ** 2 / (1.0 + (k * math.tan(el_b)) ** 2)    # d el_s / d el_1
        m_el = min(m_el, ANISO_MAX * m_az * d_s)
        el_1 = el_c + (el_t - el_c) / m_el
        ok = el_1 > math.radians(0.05)
        el_s = np.arctan(k * np.tan(np.clip(el_1, 1e-4, 1.5)))
        az_s = az_t / m_az
    else:
        el_src = a
        g, q = _upper_gq(el_b)
        az_s = az_t * np.cos(el_t) / g
        el_s = el_src + (el_t - el_b) / (g * q)
        ok = np.ones(np.shape(el_t), bool)
    if flip:
        az_s = -az_s
    return PHOTO_CX + az_s * PHOTO_F, PHOTO_HY - el_s * PHOTO_F, ok


def _variant_width(spec, el_b):
    kind, a, b, c, flip = spec
    if kind == 'deck':
        return int(math.ceil(2 * PHOTO_HALF_AZ * b / DA)) + 1
    g, _ = _upper_gq(el_b)
    return min(1800, int(math.ceil(2 * PHOTO_HALF_AZ * g / (math.cos(el_b) * DA))) + 1)


def _aa_sample(img, lx, ly, sx, sy):
    """Bilinear sample with a box footprint of sx x sy source pixels (taps along each axis)."""
    nx = int(np.clip(math.ceil(sx - 0.2), 1, 6))
    ny = int(np.clip(math.ceil(sy - 0.2), 1, 6))
    if nx == 1 and ny == 1:
        return _bilinear(img, lx, ly)
    acc = 0.0
    for i in range(nx):
        ox = ((i + 0.5) / nx - 0.5) * sx if nx > 1 else 0.0
        for j in range(ny):
            oy = ((j + 0.5) / ny - 0.5) * sy if ny > 1 else 0.0
            acc = acc + _bilinear(img, lx + ox, ly + oy)
    return acc / (nx * ny)


def band_variants(pyr, band_rows_el, el_b):
    """Variants (re-projected residual exemplars) available for one band of rows."""
    specs = []
    if el_b <= math.radians(34):
        specs += _lower_specs()
    if el_b >= math.radians(19):
        specs += _upper_specs()
    # above ~15 deg, lifted deck variants must come from the photo's upper rows too
    src_min = math.radians(float(np.interp(math.degrees(el_b), [15.0, 21.0], [0.0, 12.0])))
    out = []
    for spec in specs:
        wv = _variant_width(spec, el_b)
        az_t = (np.arange(wv) - (wv - 1) / 2) * DA
        el_g, az_g = np.meshgrid(band_rows_el, az_t, indexing='ij')
        px, py, ok = _variant_map(spec, el_g, az_g, el_b)
        # quick reject: centre column must be inside the photo sky somewhere
        if not ((py[:, wv // 2] > 0) & (py[:, wv // 2] < PHOTO_ROWS - 1)).any():
            continue
        if spec[0] == 'deck' and (PHOTO_HY - float(np.median(py[:, wv // 2]))) / PHOTO_F < src_min:
            continue
        fy = float(np.abs(np.gradient(py[:, wv // 2])).mean()) if len(band_rows_el) > 1 else 1.0
        fx = float(np.abs(np.gradient(px[len(band_rows_el) // 2])).mean())
        # pyramid level from the LESS minified axis; the other axis is box-filtered
        # with extra taps (anisotropic anti-aliasing: an aliased, horizontally
        # minified row that is also stretched vertically turns into comb streaks)
        lvl = int(np.clip(np.floor(np.log2(max(min(fx, fy), 1.0)) + 0.25), 0, len(pyr) - 1))
        res_l, val_l = pyr[lvl]
        s = 2 ** lvl
        lx = (px + 0.5) / s - 0.5
        ly = (py + 0.5) / s - 0.5
        inside = (lx >= 0) & (lx <= res_l.shape[1] - 1) & (ly >= 0) & (ly <= res_l.shape[0] - 1)
        vv = _bilinear(val_l, lx, ly)
        good = ok & inside & (vv > 0.995)
        if good.sum() < 0.2 * good.size:
            continue
        rv = _aa_sample(res_l, lx, ly, fx / s, fy / s)
        out.append({'S': np.log(np.maximum(rv, 1e-3)).astype(np.float32), 'M': good,
                    'X': px.astype(np.float32), 'Y': py.astype(np.float32), 'spec': spec})
    return out


# ------------------------------------------------------------- quilting
NCH = 5
ORIENT_W = 0.22      # weight of the streak-orientation channels in patch matching
SEAM_SIGMA = 9.0     # dome px: scale of the low-frequency match across quilt seams


def _orient_feat(logr, sigma=7.0):
    """Doubled-angle streak orientation (2 channels) of a log-residual image, scaled by coherence."""
    L = logr.mean(-1).astype(np.float64)
    gy, gx = np.gradient(_blur(L, 1.0))
    jxx = _blur(gx * gx, sigma); jyy = _blur(gy * gy, sigma); jxy = _blur(gx * gy, sigma)
    a = jxx - jyy; b = 2 * jxy
    mag = np.sqrt(a * a + b * b)
    coh = mag / (jxx + jyy + 1e-6)
    n = np.maximum(mag, 1e-9)
    return (ORIENT_W * coh[..., None] * np.stack([a / n, b / n], -1)).astype(np.float32)


def _sat(a):
    s = np.zeros((a.shape[0] + 1, a.shape[1] + 1), np.float64)
    s[1:, 1:] = np.cumsum(np.cumsum(a, 0), 1)
    return s


def _box_sum(sat, ph, pw):
    return sat[ph:, pw:] - sat[:-ph, pw:] - sat[ph:, :-pw] + sat[:-ph, :-pw]


def _dp_path(err):
    """Minimum-cost top-to-bottom path through err (rows, cols); returns col per row."""
    h, w = err.shape
    cost = err.copy()
    back = np.zeros((h, w), np.int64)
    idx = np.arange(w)
    for i in range(1, h):
        prev = cost[i - 1]
        left = np.concatenate([[np.inf], prev[:-1]])
        right = np.concatenate([prev[1:], [np.inf]])
        stack = np.stack([left, prev, right])
        arg = np.argmin(stack, 0)
        cost[i] += stack[arg, idx]
        back[i] = idx + arg - 1
    path = np.zeros(h, np.int64)
    path[-1] = int(np.argmin(cost[-1]))
    for i in range(h - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    return path


def _lead_extent(fil, axis):
    """Number of leading columns (axis=1) / rows (axis=0) that are mostly filled."""
    frac = fil.mean(axis=1 - axis)
    n = 0
    while n < len(frac) and frac[n] > 0.5:
        n += 1
    return n


def _seam_mask(fil, ediff, ovv, ovh):
    """New-patch weight (0..1) with minimum-error cuts on every filled side.

    Each side whose leading/trailing rows or columns are already filled gets a
    dynamic-programming cut inside an overlap window next to the empty area;
    filled pixels deeper than that window keep the old content.
    """
    ph, pw = fil.shape
    cut = np.ones((ph, pw))
    in_win = np.zeros((ph, pw), bool)
    lw = _lead_extent(fil, 1)
    rw = _lead_extent(fil[:, ::-1], 1)
    th = _lead_extent(fil, 0)
    bh = _lead_extent(fil[::-1, :], 0)

    def vcut(c0, c1, new_right):
        e = np.where(fil[:, c0:c1], ediff[:, c0:c1], 0.0)
        path = _dp_path(e)
        cols = np.arange(c1 - c0)[None, :]
        m = (cols >= path[:, None]) if new_right else (cols <= path[:, None])
        cut[:, c0:c1] = np.minimum(cut[:, c0:c1], m)
        in_win[:, c0:c1] = True

    def hcut(r0, r1, new_below):
        e = np.where(fil[r0:r1, :], ediff[r0:r1, :], 0.0).T
        path = _dp_path(e)
        rows = np.arange(r1 - r0)[:, None]
        m = (rows >= path[None, :]) if new_below else (rows <= path[None, :])
        cut[r0:r1, :] = np.minimum(cut[r0:r1, :], m)
        in_win[r0:r1, :] = True

    if 2 <= lw < pw:
        vcut(max(0, lw - ovh), lw, True)
    if 2 <= rw < pw:
        vcut(pw - rw, min(pw, pw - rw + ovh), False)
    if 2 <= th < ph:
        hcut(max(0, th - ovv), th, True)
    if 2 <= bh < ph:
        hcut(ph - bh, min(ph, ph - bh + ovv), False)
    return np.where(fil, np.where(in_win, cut, 0.0), 1.0)


def _seam_correction(D, newm, fil, sigma):
    """Smooth offset that removes the low-frequency step along a cut.

    D = old - new content, newm = new-patch weight (0/1) with the cut, fil =
    pixels where old content exists.  The offset is measured only in a thin
    band along the cut (both sides, where both images exist), averaged along
    the cut at scale sigma and faded out within ~2 sigma of it, so the new
    patch keeps its own structure and only the colour step disappears.
    """
    soft = _blur(newm.astype(np.float64), 1.5)
    band = (soft > 0.02) & (soft < 0.98) & fil
    if band.sum() < 8:
        return np.zeros(D.shape, np.float32)
    wb = band.astype(np.float64)
    num = _blur(D.astype(np.float64) * wb[..., None], sigma)
    den = _blur(wb, sigma)
    dref = float(np.median(den[band]))
    corr = num / np.maximum(den, 1e-9)[..., None]
    fade = _smoothstep(0.0, 0.8 * dref, den)
    return (corr * fade[..., None]).astype(np.float32)


def band_layout(band_el):
    """Row bands (r0, ph, ovv, pw, ovh) from the top of the band grid down."""
    hb = len(band_el)
    bands = []
    r = 0
    while True:
        el_here = band_el[min(r + 40, hb - 1)]
        if math.degrees(band_el[min(r + 92, hb - 1)]) < 4.2:
            ph, ovv, pw, ovh = 32, 10, 128, 32
        elif math.degrees(el_here) > 21.0:
            # bigger patches up high keep the photo's large cloud masses intact
            pw = int(np.clip(170 / max(math.cos(el_here), 0.3), 170, 320))
            ph, ovv, ovh = 124, 32, max(40, pw // 4)
        else:
            pw = int(np.clip(120 / max(math.cos(el_here), 0.3), 120, 256))
            ph, ovv, ovh = 92, 26, max(30, pw // 4)
        if r + ph > hb:
            r = hb - ph
        bands.append((r, ph, ovv, pw, ovh))
        if r + ph >= hb:
            return bands
        r += ph - ovv


def _first_run(idx):
    """First contiguous run of a sorted index array."""
    if len(idx) == 0:
        return idx
    br = np.nonzero(np.diff(idx) > 1)[0]
    return idx[:br[0] + 1] if len(br) else idx


def _photo_paste_alpha(out, plog, palpha, pvalid, c0, c1, r0, sw=64, sh=48):
    """Alpha for pasting the photo back: minimum-error cuts along its left, right
    and top edges (both images exist there), ragged alpha along the hole/hills."""
    e = ((plog[..., :3] - out[..., :3]) ** 2).sum(-1)
    A = np.ones(pvalid.shape, np.float64)

    def biased(err):
        # keep the cut off the strip borders unless the error really asks for it
        t = (np.arange(err.shape[1]) + 0.5) / err.shape[1]
        return err + 0.6 * float(np.median(err)) * (1 - np.sin(np.pi * t))[None, :]

    rows = _first_run(np.nonzero(pvalid[:, c0:c0 + sw].all(1))[0])
    if len(rows) > 2:
        path = _dp_path(biased(e[rows][:, c0:c0 + sw]))
        for i, r in enumerate(rows):
            A[r, :c0 + path[i]] = 0.0
    rows = _first_run(np.nonzero(pvalid[:, c1 - sw:c1].all(1))[0])
    if len(rows) > 2:
        path = _dp_path(biased(e[rows][:, c1 - sw:c1]))
        for i, r in enumerate(rows):
            A[r, c1 - sw + path[i] + 1:] = 0.0
    cols = np.nonzero(pvalid[r0:r0 + sh, :].all(0))[0]
    if len(cols) > 2:
        path = _dp_path(biased(e[r0:r0 + sh][:, cols].T))
        for j, c in enumerate(cols):
            A[:r0 + path[j], c] = 0.0
    A = _blur(A, 2.6) * pvalid
    return (A * palpha).astype(np.float32)


def _photo_salience(stats, us, shape):
    """Local high-pass energy (luminance + coral/violet chroma) of the photo
    residual, ~1 at the 90th percentile, on the usage grid (us px cells)."""
    lr = np.log(np.maximum(stats['resid'], 1e-3))
    lum = lr @ np.array([0.2126, 0.7152, 0.0722])
    chroma = lr[..., 0] - lr[..., 2]
    e = 0.0
    for a, wgt in ((lum, 1.0), (chroma, 0.5)):
        hp = a - _blur(a, 6.0)
        e = e + wgt * np.sqrt(_blur(hp * hp, 8.0))
    v = stats['valid']
    e = np.where(v, e, 0.0)
    e = e / max(float(np.quantile(e[v], 0.9)), 1e-6)
    h, w = shape
    out = np.zeros(shape)
    hh, ww = (e.shape[0] // us) * us, (e.shape[1] // us) * us
    blk = e[:hh, :ww].reshape(hh // us, us, ww // us, us).mean((1, 3))
    out[:blk.shape[0], :blk.shape[1]] = np.clip(blk, 0.0, 2.0)
    return out


def _running_mean(a, k, axis=0):
    """Centred running mean of length k along an axis (edges use partial windows)."""
    a = np.moveaxis(a, axis, 0)
    cs = np.concatenate([np.zeros((1,) + a.shape[1:]), np.cumsum(a, 0)], 0)
    n = a.shape[0]
    i = np.arange(n)
    lo = np.clip(i - k // 2, 0, n); hi = np.clip(i + k // 2 + 1, 0, n)
    out = (cs[hi] - cs[lo]) / (hi - lo).reshape((-1,) + (1,) * (a.ndim - 1))
    return np.moveaxis(out, 0, axis)


def heal_straight_seams(logr, protect, steps_ok=None, k=11, r=7, thr=0.007, ratio=1.6, passes=2):
    """Remove straight column-aligned colour steps (patch corners where two cuts meet).

    A step between neighbouring columns that keeps the same value over k rows is
    not cloud structure (the sky has no vertical straight edges); it is cancelled
    and re-spread evenly over 2r+1 columns (a local gradient-domain fix).
    ``steps_ok`` (W-1,) bool limits which column steps may be healed.
    Works in place on logr (H, W, 3); protect (H, W) bool is left untouched.
    """
    for _ in range(passes):
        L = logr.mean(-1).astype(np.float64)
        S = L[:, 1:] - L[:, :-1]
        Sc = _running_mean(S, k, 0)
        A = _running_mean(np.abs(S), k, 0)
        nb = np.zeros_like(A)
        nb[:, 3:-3] = 0.25 * (A[:, :-6] + A[:, 1:-5] + A[:, 5:-1] + A[:, 6:])
        flag = (np.abs(Sc) > thr) & (np.abs(Sc) > ratio * nb) & (np.abs(Sc) > 0.6 * A)
        flag &= ~(protect[:, 1:] | protect[:, :-1])
        if steps_ok is not None:
            flag &= steps_ok[None, :]
        if not flag.any():
            return 0
        n_flag = int(flag.sum())
        for c in range(3):
            Sk = _running_mean((logr[:, 1:, c] - logr[:, :-1, c]).astype(np.float64), k, 0)
            F = np.where(flag, Sk, 0.0)
            G = -F + _running_mean(F, 2 * r + 1, 1)
            corr = np.concatenate([np.zeros((G.shape[0], 1)), np.cumsum(G, 1)], 1)
            logr[..., c] += corr.astype(logr.dtype)
    return n_flag


def quilt(stats, band_el, pinned=None, rng=None, verbose=False, n_sub=10):
    """Quilt the 180-degree band grid (rows = band_el) from photo re-projections.

    pinned: optional (logR, mask, photo xy) kept verbatim (the photo at its true place).
    Returns logR (Hb, 4096, 3) float32.
    """
    rng = rng or np.random.default_rng(SEED)
    pyr = _photo_pyramid(stats['resid'], stats['valid'])
    hb, W = len(band_el), DOME_W
    out = np.zeros((hb, W, NCH), np.float32)
    filled = np.zeros((hb, W), bool)
    src = np.full((hb, W, 2), -1.0, np.float32)
    us = 4
    U = np.zeros((PHOTO_ROWS // us + 2, 1086 // us + 2), np.float64)

    SAL = _photo_salience(stats, us, U.shape)

    def mark_usage(px, py, wgt):
        ix = np.clip((px / us).astype(int), 0, U.shape[1] - 1)
        iy = np.clip((py / us).astype(int), 0, U.shape[0] - 1)
        np.add.at(U, (iy.ravel(), ix.ravel()), np.asarray(wgt).ravel() * 0.05)

    if pinned is not None:
        plog, palpha, pxy, pvalid = pinned
        plog = np.concatenate([plog, _orient_feat(plog)], -1)
        pc = np.nonzero(pvalid.any(0))[0]; pr = np.nonzero(pvalid.any(1))[0]
        pc0, pc1, pr0 = int(pc.min()), int(pc.max()) + 1, int(pr.min())
        core = np.zeros_like(pvalid)
        core[pr0 + 90:, pc0 + 110:pc1 - 110] = True     # quilt still runs under the edge strips
        hard = (palpha > 0.995) & core
        src[hard] = pxy[hard]
        mark_usage(pxy[..., 0][hard], pxy[..., 1][hard], np.full(int(hard.sum()), 1.0))
    else:
        plog = palpha = None
        hard = np.zeros((hb, W), bool)

    J = 3
    t0 = time.time()
    n_patch = 0
    n_var = 0
    for (r0, ph, ovv, pw, ovh) in band_layout(band_el):
        ys0 = max(0, r0 - J); ys1 = min(hb, r0 + ph + J)
        hs = ys1 - ys0
        el_b = float(band_el[r0 + ph // 2])
        # up high: stronger penalties for re-using photo areas and for its few
        # distinctive high-contrast patches (they become an obvious repeated motif)
        hi = float(_smoothstep(16.0, 24.0, math.degrees(el_b)))
        w_use = 1.0 + 4.0 * hi
        w_sal = 3.0 * hi
        vars_ = band_variants(pyr, band_el[ys0:ys1], el_b)
        prepared = []
        for v in vars_:
            S, M = v['S'], v['M']
            if S.shape[1] < pw + 1:
                continue
            okp = _box_sum(_sat((~M).astype(np.float64)), ph, pw) < 0.5
            if not okp.any():
                continue
            S = np.concatenate([S, _orient_feat(S)], -1)
            v['S'] = S
            v['ok'] = okp
            v['FS'] = [np.fft.rfft2(S[..., c]) for c in range(NCH)]
            v['FS2'] = np.fft.rfft2((S ** 2).sum(-1) * M)
            prepared.append(v)
        if not prepared:
            raise RuntimeError(f'no exemplar for band at row {r0} (el {math.degrees(el_b):.1f})')
        n_var += len(prepared)
        cpos = list(range(0, W - pw, pw - ovh)) + [W - pw]
        for c0 in cpos:
            reg = (slice(r0, r0 + ph), slice(c0, c0 + pw))
            fil = filled[reg]
            if fil.mean() > 0.985:
                continue
            if hard[reg].mean() > 0.97:
                # deep inside the photo: take the photo itself (it is pasted on top later anyway)
                out[reg] = np.where(fil[..., None], out[reg], plog[reg])
                filled[reg] = True
                continue
            if plog is not None:
                g = palpha[reg] * (~fil)
                Wm = np.maximum(fil.astype(np.float32), 0.6 * g).astype(np.float32)
                T = np.where(fil[..., None], out[reg], plog[reg])
            else:
                Wm = fil.astype(np.float32)
                T = out[reg]
            nW = float(Wm.sum())
            # photo pixels already used close by (prevents adjacent copies / mirror pairs)
            L = np.zeros_like(U)
            for rad, wgt in ((1, 1.0),):
                wr0, wr1 = max(0, r0 - ph // 2), min(hb, r0 + ph + ph // 2)
                wc0, wc1 = max(0, c0 - rad * pw), min(W, c0 + (rad + 1) * pw)
                sx = src[wr0:wr1:3, wc0:wc1:3, 0].ravel(); sy = src[wr0:wr1:3, wc0:wc1:3, 1].ravel()
                okk = sx >= 0
                if okk.any():
                    Lm = np.zeros_like(U)
                    Lm[np.clip((sy[okk] / us).astype(int), 0, U.shape[0] - 1),
                       np.clip((sx[okk] / us).astype(int), 0, U.shape[1] - 1)] = 1.0
                    L = np.maximum(L, wgt * Lm)
            L = np.maximum(L, 0.6 * _blur(L, 1.5))
            sub = (prepared if len(prepared) <= n_sub else
                   [prepared[i] for i in rng.choice(len(prepared), n_sub, replace=False)])
            cands = []   # (err, usage, vi, y, x)
            errs_all = []
            if nW > 0:
                TT = float((Wm[..., None] * T ** 2).sum())
            for vi, v in enumerate(sub):
                S = v['S']; hs_v, ws_v = S.shape[:2]
                if nW > 0:
                    FW = np.fft.rfft2(Wm, s=(hs_v, ws_v))
                    spec = v['FS2'] * np.conj(FW)
                    for c in range(NCH):
                        spec = spec - 2 * v['FS'][c] * np.conj(np.fft.rfft2(Wm * T[..., c], s=(hs_v, ws_v)))
                    err = (np.fft.irfft2(spec, s=(hs_v, ws_v))[:hs_v - ph + 1, :ws_v - pw + 1] + TT) / (NCH * nW)
                else:
                    err = rng.random((hs_v - ph + 1, ws_v - pw + 1)) * 1e-3
                uimg = U[np.clip((v['Y'] / us).astype(int), 0, U.shape[0] - 1),
                         np.clip((v['X'] / us).astype(int), 0, U.shape[1] - 1)]
                iy = np.clip((v['Y'] / us).astype(int), 0, U.shape[0] - 1)
                ix = np.clip((v['X'] / us).astype(int), 0, U.shape[1] - 1)
                usage = _box_sum(_sat(uimg), ph, pw) / (ph * pw)
                salience = _box_sum(_sat(SAL[iy, ix]), ph, pw) / (ph * pw) if w_sal > 0 else usage * 0
                local = _box_sum(_sat(L[iy, ix]), ph, pw) / (ph * pw)
                jit = np.abs(np.arange(hs_v - ph + 1) + ys0 - r0)[:, None] * 0.0
                ok = v['ok']
                ys, xs = np.nonzero(ok)
                e = np.maximum(err[ys, xs], 0) + jit[ys, 0]
                cands.append((e, usage[ys, xs] * w_use + w_sal * salience[ys, xs],
                              np.full(len(ys), vi), ys, xs, local[ys, xs]))
            e = np.concatenate([c[0] for c in cands]); u = np.concatenate([c[1] for c in cands])
            vi_a = np.concatenate([c[2] for c in cands]); y_a = np.concatenate([c[3] for c in cands])
            x_a = np.concatenate([c[4] for c in cands])
            lu = np.concatenate([c[5] for c in cands])
            # quality first (best ~0.5 %), then prefer photo areas not used next door / used rarely
            e_min = float(e.min())
            q = float(np.quantile(e, 0.005)) if len(e) > 400 else float(np.quantile(e, 0.1))
            span = max(q - e_min, 1e-6)
            good = e <= q
            score = ((e[good] - e_min) / span + u[good] + 1.5 * lu[good]
                     + 0.15 * rng.random(int(good.sum())))
            pick = int(np.nonzero(good)[0][int(np.argmin(score))])
            v = sub[int(vi_a[pick])]; yy, xx = int(y_a[pick]), int(x_a[pick])
            P = v['S'][yy:yy + ph, xx:xx + pw]
            if nW > 0:
                delta = ((T - P) * Wm[..., None]).sum((0, 1)) / nW
                delta[3:] = 0.0
                Wm = (Wm > 0).astype(np.float32)
                # fade the correction away from the filled side so it only removes the step
                dist = _blur(Wm.astype(np.float64), max(ph, pw) / 3.0)
                P = P + (0.35 + 0.5 * dist / max(dist.max(), 1e-6))[..., None] * delta[None, None, :]
            Pxy = (v['X'][yy:yy + ph, xx:xx + pw], v['Y'][yy:yy + ph, xx:xx + pw])
            # minimum-error seams over the left / top overlaps
            ediff = ((P[..., :3] - T[..., :3]) ** 2).sum(-1)
            newm = _seam_mask(fil, ediff, ovv, ovh)
            if fil.any():
                P = P.copy()
                P[..., :3] += _seam_correction(T[..., :3] - P[..., :3], newm, fil, SEAM_SIGMA)
            m = _blur(newm, 1.8)
            m = np.where(fil, m, 1.0)
            out[reg] = (T * (1 - m[..., None]) + P * m[..., None]).astype(np.float32)
            src[reg] = np.where(m[..., None] > 0.5, np.stack(Pxy, -1), src[reg])
            filled[reg] = True
            mark_usage(Pxy[0], Pxy[1], m)
            n_patch += 1
    if plog is not None:
        a = _photo_paste_alpha(out, plog, palpha, pvalid, pc0, pc1, pr0)[..., None]
        # remove the low-frequency step along the paste edges (straight left/right
        # cuts, ragged hill/hair edges): the quilt side is offset toward the photo
        c0, c1 = max(0, pc0 - 160), min(W, pc1 + 160)
        a2 = a[:, c0:c1, 0].astype(np.float64)
        corr = _seam_correction(plog[:, c0:c1, :3] - out[:, c0:c1, :3], (a2 > 0.5).astype(np.float64),
                                np.ones(a2.shape, bool), 1.6 * SEAM_SIGMA)
        out[:, c0:c1, :3] += corr * (1.0 - a2[..., None]).astype(np.float32)
        out = out * (1 - a) + plog * a
        protect = _blur(a[..., 0].astype(np.float64), 4.0) > 0.2
    else:
        protect = np.zeros((hb, W), bool)
    # straight seams left where two patch cuts meet (mostly the right edge of a
    # patch inside the band's top overlap): vertical ones anywhere, horizontal
    # ones only on the band-overlap rows (natural streaks are horizontal)
    o3 = np.ascontiguousarray(out[..., :3])
    nv = heal_straight_seams(o3, protect)
    rows_ok = np.zeros(hb, bool)
    for (r0, ph, ovv, pw, ovh) in band_layout(band_el):
        for rr in (r0, r0 + ovv):
            rows_ok[max(0, rr - 3):rr + 4] = True
    oT = np.ascontiguousarray(o3.transpose(1, 0, 2))
    nh = heal_straight_seams(oT, protect.T, steps_ok=rows_ok[:-1] | rows_ok[1:], k=21, r=6)
    o3 = oT.transpose(1, 0, 2)
    out = o3
    if verbose:
        print(f'  healed straight seams: {nv} vertical, {nh} horizontal step pixels')
    if verbose:
        print(f'  quilted {n_patch} patches ({n_var} band-variants) in {time.time() - t0:.1f}s')
    return out[..., :3]


def pinned_photo(stats, band_el, rng):
    """The photo sky itself at its true footprint on the band grid, with a ragged edge."""
    pyr = _photo_pyramid(stats['resid'], stats['valid'], 2)
    res1, val1 = pyr[1]
    az = dome_col_az(np.arange(DOME_W))
    sel = np.nonzero(np.abs(az) < (PHOTO_CX + 2) / PHOTO_F)[0]
    el_g, az_g = np.meshgrid(band_el, az[sel], indexing='ij')
    px = PHOTO_CX + az_g * PHOTO_F
    py = PHOTO_HY - el_g * PHOTO_F
    lx = (px + 0.5) / 2 - 0.5
    ly = (py + 0.5) / 2 - 0.5
    inside = (lx >= 0) & (lx <= res1.shape[1] - 1) & (ly >= 0) & (ly <= res1.shape[0] - 1)
    rv = _bilinear(res1, lx, ly)
    vin = np.where(inside, _bilinear(val1, lx, ly), 0.0)     # the photo really covers this
    vext = _bilinear(val1, lx, ly)                            # photo edges extended: only hole/hill edges remain
    hb = len(band_el)
    plog = np.zeros((hb, DOME_W, 3), np.float32)
    pval = np.zeros((hb, DOME_W), np.float64)
    pext = np.ones((hb, DOME_W), np.float64)
    pxy = np.zeros((hb, DOME_W, 2), np.float32)
    plog[:, sel] = np.log(np.maximum(rv, 1e-3))
    pval[:, sel] = vin
    pext[:, sel] = vext
    pxy[:, sel, 0] = px; pxy[:, sel, 1] = py
    # ragged, eroded edge along the hair hole and the hills (the straight photo edges are cut later)
    noise = _blur(rng.standard_normal((hb, DOME_W)), 9.0)
    noise /= noise.std() + 1e-9
    soft = _blur((pext > 0.995).astype(np.float64), 16.0)
    thr = np.clip(0.72 + 0.18 * np.clip(noise, -2, 2), 0.4, 0.95)
    pvalid = pval > 0.995
    alpha = _smoothstep(-0.12, 0.12, soft - thr) * (pext > 0.995) * pvalid
    return plog, alpha.astype(np.float32), pxy, pvalid


# ------------------------------------------------------ colour by elevation
def colour_profile(stats, el):
    """Display-linear mean sky colour by elevation (photo inside its range)."""
    pel = stats['prof_el'][::-1]            # ascending
    prof = stats['prof'][::-1]
    lo, hi = math.radians(4.6), math.radians(16.6)
    ctrl_lo = [(-12, (62, 50, 54)), (-6, (84, 68, 74)), (-3, (128, 98, 108)), (-1.5, (178, 128, 138)),
               (-0.5, (228, 158, 162)), (0.0, (248, 170, 170)), (0.6, (249, 170, 170)),
               (1.6, (248, 166, 171)), (3.0, (246, 160, 173))]
    ctrl_hi = [(20, (169, 128, 182)), (26, (164, 126, 181)), (35, (158, 123, 180)), (50, (151, 120, 179)),
               (70, (145, 118, 178)), (90, (141, 117, 177))]
    els, cols = [], []
    for e, c in ctrl_lo:
        els.append(math.radians(e)); cols.append(C.srgb_to_linear(np.array(c) / 255.0))
    grid = np.linspace(lo, hi, 25)
    for g in grid:
        els.append(g); cols.append(np.array([np.interp(g, pel, prof[:, i]) for i in range(3)]))
    for e, c in ctrl_hi:
        els.append(math.radians(e)); cols.append(C.srgb_to_linear(np.array(c) / 255.0))
    els = np.array(els); cols = np.array(cols)
    fine = np.linspace(math.radians(-14), math.radians(91), 2100)
    fc = np.stack([np.interp(fine, els, cols[:, i]) for i in range(3)], -1)
    # gentle smoothing (0.6 deg) for C1 joins
    step = fine[1] - fine[0]
    fc = _blur(fc[:, None, :], math.radians(0.6) / step, 0)[:, 0, :]
    return np.stack([np.interp(el, fine, fc[:, i]) for i in range(3)], -1)


def chroma_guard(disp, stats, T):
    """Limit G/R to the photo's range (or the row's own mean ratio): no cyan casts."""
    lin = stats['lin'][stats['valid']]
    gr = float(np.quantile(lin[:, 1] / np.maximum(lin[:, 0], 1e-4), 0.995))
    lim = np.maximum(gr, 1.08 * T[:, 1] / np.maximum(T[:, 0], 1e-4))[:, None, None]
    R = disp[..., 0:1]
    G = disp[..., 1:2]
    over = np.maximum(G - lim * R, 0)
    return np.concatenate([R, G - 0.85 * over, disp[..., 2:3]], -1)


def soft_knee(rgb, knee=0.66, ceiling=0.862):
    """Hue-preserving soft clip of the display peak to what an 8-bit texel can show."""
    p = rgb.max(-1, keepdims=True)
    span = ceiling - knee
    p2 = np.where(p > knee, knee + span * (1 - np.exp(-(p - knee) / span)), p)
    return rgb * (p2 / np.maximum(p, 1e-9))


# ------------------------------------------------------- large-scale field
DECK_WAVELENGTH = 4.0        # cloud-deck heights per cycle of the large-scale field
DECK_CONTRAST = 0.35         # relative cloud-texture contrast change at |M| = 1
DECK_TINT = (0.10, 0.02, -0.06)   # log RGB shift at M = +1 (coral-lit); -M = lavender


def deck_field(el_rows, az_cols, seed=SEED + 11):
    """Smooth fbm (~-1..1) painted on a horizontal cloud deck at height 1 and seen
    from below: flatter, denser bands toward the horizon, large blobs overhead."""
    n = 1024
    span = 64.0                                      # deck units across the noise tile
    f = C.fbm_tileable((n, n), octaves=3, base_freq=int(round(span / DECK_WAVELENGTH)),
                       persistence=0.45, seed=seed)
    f = (f - f.mean()) / (f.std() + 1e-9)
    el = np.clip(el_rows, math.radians(1.0), None)[:, None]
    rho = np.minimum(1.0 / np.tan(el), 30.0)          # deck distance (capped near the horizon)
    x = rho * np.sin(az_cols)[None, :]
    y = rho * np.cos(az_cols)[None, :]
    px = (x / span * n) % n
    py = (y / span * n) % n
    fw = np.concatenate([f, f[:, :1]], 1)
    fw = np.concatenate([fw, fw[:1]], 0)
    v = _bilinear(fw, px, py)
    return np.tanh(0.8 * v).astype(np.float32)


# --------------------------------------------------------------- assembly
EL_B_LO, EL_B_HI = math.radians(1.2), math.radians(86.0)


def synthesize_dome(verbose=True):
    """Return (display_linear (H, W, 3) float32, info dict) for the dome texture."""
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    rgb, valid = load_exemplar()
    stats = photo_statistics(rgb, valid)
    el_rows = dome_row_elev(np.arange(DOME_H))
    az_cols = dome_col_az(np.arange(DOME_W))
    jb0 = int(math.ceil(elev_to_dome_row(EL_B_HI)))
    jb1 = int(math.floor(elev_to_dome_row(EL_B_LO))) + 1
    band_el = el_rows[jb0:jb1]
    if verbose:
        print(f'band rows {jb0}..{jb1} ({len(band_el)}), el {math.degrees(band_el[-1]):.2f}..{math.degrees(band_el[0]):.2f}')
    pinned = pinned_photo(stats, band_el, rng)
    logB = quilt(stats, band_el, pinned=pinned, rng=rng, verbose=verbose)
    logR = np.zeros((DOME_H, DOME_W, 3), np.float32)
    logR[jb0:jb1] = logB
    del logB
    w_photo = np.zeros((DOME_H, DOME_W), np.float32)
    w_photo[jb0:jb1] = pinned[1]
    eld = np.degrees(el_rows)
    # contrast by elevation: fade into the horizon glow, soften toward the zenith
    g_lo = np.interp(eld, [math.degrees(EL_B_LO), 1.6, 2.3, 3.2, 4.2], [0.0, 0.4, 0.68, 0.88, 1.0])
    g_hi = 1.0 - 0.38 * _smoothstep(28.0, 72.0, eld) - 0.62 * _smoothstep(74.0, 86.0, eld)
    gamma = np.clip(g_lo * g_hi, 0, 1).astype(np.float32)
    logR *= gamma[:, None, None]
    # finer texture softens upward, like the photo's own top rows (large soft
    # lavender masses): the magnified fine detail up there otherwise reads crunchy
    hf = (1.0 - 0.3 * _smoothstep(18.0, 45.0, eld)).astype(np.float32)
    r1 = int(np.nonzero(hf < 0.999)[0].max()) + 1
    low = _blur(logR[:r1 + 12], 3.0)[:r1].astype(np.float32)
    logR[:r1] = low + (logR[:r1] - low) * hf[:r1, None, None]
    del low
    # large-scale variation on the cloud deck: coral-lit, thinner regions vs
    # denser lavender ones (the quilt alone is too evenly mixed at 10..30 deg
    # scales).  Off on the photo itself, faded with the cloud contrast.
    M = deck_field(el_rows, az_cols)
    keep = _blur(w_photo, 40.0)
    wl = (gamma[:, None] * (1.0 - np.clip(2.0 * keep, 0.0, 1.0))).astype(np.float32)
    Mw = (M * wl)[..., None]
    logR *= 1.0 + DECK_CONTRAST * Mw
    logR += Mw * np.asarray(DECK_TINT, np.float32)
    del M, keep, wl, Mw
    # mirror folds at |az| = 90: blend toward an azimuth blur with reflect padding (C1 across the fold)
    t = _smoothstep(79.0, 90.0, np.degrees(np.abs(az_cols))).astype(np.float32)
    sig = 28.0
    r = int(3 * sig)
    pad = np.concatenate([logR[:, r:0:-1], logR, logR[:, -2:-r - 2:-1]], 1)
    k = _gauss1d(sig).astype(np.float32)
    edge_cols = np.nonzero(t > 0)[0]
    blurred = np.zeros((DOME_H, len(edge_cols), 3), np.float32)
    for i, wgt in enumerate(k):
        blurred += wgt * pad[:, edge_cols + i]
    logR[:, edge_cols] = (1 - t[edge_cols, None]) * logR[:, edge_cols] + t[edge_cols, None] * 0.85 * blurred
    del pad, blurred
    # make the row means exactly the colour profile (exp(logR) averages to 1 per row)
    ratio = np.exp(logR)
    rmean = ratio[:, 300:-300].mean(1)                     # (H, 3), away from the folds
    # rows the photo covers are normalised on the photo itself, so the real clouds
    # keep exactly the photo's colours (the quilt around them follows the same shift)
    wsum = w_photo.sum(1)
    rmean_p = (ratio * w_photo[..., None]).sum(1) / np.maximum(wsum, 1e-6)[:, None]
    b = np.clip(wsum / (0.5 * 2 * PHOTO_HALF_AZ / DA), 0.0, 1.0)[:, None]
    rmean = b * rmean_p + (1 - b) * rmean
    del w_photo
    rmean = _blur(rmean[:, None, :], 12.0, 0)[:, 0, :]
    ratio /= rmean[:, None, :]
    T = colour_profile(stats, el_rows).astype(np.float32)               # (H, 3)
    s2 = np.sin(az_cols) ** 2
    A = np.stack([1 - 0.10 * s2, 1 - 0.07 * s2, 1 - 0.04 * s2], -1).astype(np.float32)  # (W, 3)
    disp = T[:, None, :] * A[None, :, :] * ratio
    disp = chroma_guard(disp, stats, T)
    # hue-preserving soft clip to what the display can show (8-bit texel through
    # PBR Neutral peaks at ~0.86 linear; plain sRGB reaches 1.0)
    disp = soft_knee(disp, 0.66, 0.862) if _neutral(None) else soft_knee(disp, 0.84, 1.0)
    if verbose:
        print(f'dome synthesised in {time.time() - t0:.1f}s')
    return disp.astype(np.float32), {'stats': stats}


def _encode(disp_lin, rng):
    tex = display_to_texture(disp_lin)
    tex = tex + (rng.random(tex.shape[:2])[..., None] - rng.random(tex.shape[:2])[..., None]) / 255.0
    return np.clip(tex, 0, 1).astype(np.float32)


def equirect_from_dome(dome_tex_lin):
    """Blender equirect (u = 0.25 + az/2pi, v = 0.5 + el/pi) from the dome's scene-linear values."""
    h, w = dome_tex_lin.shape[:2]
    f = 4
    small = dome_tex_lin.reshape(h // f, f, w // f, f, 3).mean((1, 3))
    j = np.arange(EQ_H); i = np.arange(EQ_W)
    v = 1.0 - (j + 0.5) / EQ_H
    u = (i + 0.5) / EQ_W
    el = (v - 0.5) * math.pi
    az = (u - 0.25) * 2 * math.pi
    az = (az + math.pi) % (2 * math.pi) - math.pi
    azm = np.where(np.abs(az) <= math.pi / 2, az, np.sign(az) * (math.pi - np.abs(az)))
    col = (0.5 + azm / math.pi) * w - 0.5
    row = elev_to_dome_row(np.maximum(el, ELMIN))
    cc, rr = np.meshgrid((col + 0.5) / f - 0.5, (row + 0.5) / f - 0.5)
    out = _bilinear(small, cc, rr)
    ground = C.srgb_to_linear(np.array([60, 48, 50]) / 255.0)
    t = _smoothstep(0.0, math.radians(-1.5), el)[:, None, None]
    out = out * (1 - t) + ground * t
    return out


def generate_textures(force: bool = False) -> dict:
    """Write sky_dome.png and sky_equirect.png (skips if present unless force)."""
    paths = {'dome': C.tex_path(DOME_NAME), 'equirect': C.tex_path(EQUIRECT_NAME)}
    if not force and all(p.exists() for p in paths.values()):
        made_for = _load_info().get('display_transform', 'Khronos PBR Neutral')
        if made_for == DISPLAY_TRANSFORM:
            return paths
        print(f'sky: cached textures were made for {made_for}, rebuilding for {DISPLAY_TRANSFORM}')
    rng = np.random.default_rng(SEED + 1)
    disp, _ = synthesize_dome()
    tex = _encode(disp, rng)
    C.save_image(DOME_NAME, tex)
    eq = equirect_from_dome(C.srgb_to_linear(tex))
    C.save_image(EQUIRECT_NAME, _dither_srgb(C.linear_to_srgb(eq), rng))
    _update_info(disp, tex)
    return paths


def _dither_srgb(srgb, rng):
    return np.clip(srgb + (rng.random(srgb.shape[:2])[..., None] - rng.random(srgb.shape[:2])[..., None]) / 255.0, 0, 1)


def _update_info(disp, tex):
    el = dome_row_elev(np.arange(DOME_H))
    eld = np.degrees(el)
    hor = (eld >= 0) & (eld <= 6)
    zen = eld >= 75
    def mean_srgb(a, rows):
        return [int(round(x)) for x in (C.linear_to_srgb(a[rows].reshape(-1, 3).mean(0)) * 255)]
    disp_s = disp
    info = {
        'horizon_display_srgb': mean_srgb(disp_s, hor),
        'zenith_display_srgb': mean_srgb(disp_s, zen),
        'horizon_texture_srgb': [int(round(x)) for x in tex[hor].reshape(-1, 3).mean(0) * 255],
        'zenith_texture_srgb': [int(round(x)) for x in tex[zen].reshape(-1, 3).mean(0) * 255],
        'display_transform': DISPLAY_TRANSFORM,
        'pbr_neutral_compensated': _neutral(None),
    }
    SKY_INFO.update(info)
    C.tex_path(INFO_NAME).write_text(json.dumps({k: v for k, v in SKY_INFO.items()}, indent=2, default=list))


def _load_info():
    """Refresh SKY_INFO from textures/sky_info.json; returns the file's own dict."""
    p = C.tex_path(INFO_NAME)
    if p.exists():
        try:
            d = json.loads(p.read_text())
            SKY_INFO.update(d)
            return d
        except Exception:
            pass
    return {}


_load_info()


# ------------------------------------------------------------- Blender side
def _dome_u(az):
    """Mirrored-azimuth u of the dome mapping (az in radians, any range)."""
    az = (np.asarray(az, dtype=np.float64) + math.pi) % (2 * math.pi) - math.pi
    azm = np.where(np.abs(az) <= math.pi / 2, az, np.sign(az) * (math.pi - np.abs(az)))
    return 0.5 + azm / math.pi


def _dome_v(el):
    return np.clip((np.asarray(el, dtype=np.float64) - ELMIN) / (math.pi / 2 - ELMIN), 0.0, 1.0)


def dome_mesh(name='Lavender sunset sky dome', radius=6000.0, n_az=64):
    """Inward-facing UV sphere with the sky_dome mapping baked into per-corner UVs.

    Vertex columns sit exactly on az = 0, +-90, 180 (the folds of the mirrored
    mapping, so no face straddles one); rings sit exactly on ELMIN and 0 deg.
    """
    az = -math.pi + np.arange(n_az) * (2 * math.pi / n_az)     # includes -180, -90, 0, 90
    ring_el = np.radians(np.concatenate([[-64.0, -38.0], np.arange(-12.0, 89.0, 2.0)]))
    nr = len(ring_el)
    ce, se = np.cos(ring_el), np.sin(ring_el)
    verts = np.zeros((nr * n_az + 2, 3))
    for r in range(nr):
        verts[r * n_az:(r + 1) * n_az] = np.stack([ce[r] * np.sin(az), ce[r] * np.cos(az),
                                                    np.full(n_az, se[r])], -1) * radius
    south, north = nr * n_az, nr * n_az + 1
    verts[south] = (0, 0, -radius)
    verts[north] = (0, 0, radius)
    faces, uvs = [], []

    def u_of(a, a_ref):
        # u of azimuth a, evaluated on the same side of a fold as the face (a_ref = face centre)
        if abs(abs(a) - math.pi) < 1e-9:
            a = math.copysign(math.pi, a_ref)
        return float(_dome_u(a))

    for r in range(nr - 1):
        for i in range(n_az):
            j = (i + 1) % n_az
            a0, a1 = az[i], az[i] + 2 * math.pi / n_az
            ac = 0.5 * (a0 + a1)
            # inward normal: (lower i, lower j, upper j, upper i) reversed -> see check below
            f = (r * n_az + i, (r + 1) * n_az + i, (r + 1) * n_az + j, r * n_az + j)
            faces.append(f)
            uvs += [(u_of(a0, ac), float(_dome_v(ring_el[r]))), (u_of(a0, ac), float(_dome_v(ring_el[r + 1]))),
                    (u_of(a1, ac), float(_dome_v(ring_el[r + 1]))), (u_of(a1, ac), float(_dome_v(ring_el[r])))]
    for i in range(n_az):
        j = (i + 1) % n_az
        a0, a1 = az[i], az[i] + 2 * math.pi / n_az
        ac = 0.5 * (a0 + a1)
        top = nr - 1
        faces.append((top * n_az + i, north, top * n_az + j))
        uvs += [(u_of(a0, ac), float(_dome_v(ring_el[top]))), (float(_dome_u(ac)), 1.0),
                (u_of(a1, ac), float(_dome_v(ring_el[top])))]
        faces.append((south, i, j))
        uvs += [(float(_dome_u(ac)), 0.0), (u_of(a0, ac), 0.0), (u_of(a1, ac), 0.0)]
    me = C.mesh_from_arrays(name, verts, faces, uvs=np.array(uvs), smooth=False)
    # make sure the faces look inward
    p = me.polygons[n_az * 10]
    if np.dot(np.array(p.normal), np.array(p.center)) > 0:
        me.flip_normals()
    return me


def build_sky(radius: float = 6000.0, collection=None):
    """Create the camera-only sky dome object and the 'Lavender dusk sky' world.

    Returns the dome object (named 'Lavender sunset sky dome').
    """
    generate_textures()
    old = bpy.data.objects.get(DOME_OBJECT_NAME)
    if old is not None:
        bpy.data.objects.remove(old, do_unlink=True)
    me = dome_mesh(DOME_OBJECT_NAME, radius)
    mat = C.unlit_material('Sky dome', DOME_NAME)
    for n in mat.node_tree.nodes:
        if n.type == 'TEX_IMAGE':
            n.extension = 'EXTEND'          # clamp at the azimuth folds and the zenith row
            n.interpolation = 'Linear'
    me.materials.append(mat)
    obj = C.object_from_mesh(DOME_OBJECT_NAME, me, collection)
    obj.visible_camera = True
    for attr in ('visible_diffuse', 'visible_glossy', 'visible_transmission',
                 'visible_volume_scatter', 'visible_shadow'):
        setattr(obj, attr, False)
    obj['sky_mapping'] = SKY_INFO['mapping']
    # lighting world
    world = bpy.data.worlds.get(WORLD_NAME) or bpy.data.worlds.new(WORLD_NAME)
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputWorld'); out.location = (300, 0)
    bg = nt.nodes.new('ShaderNodeBackground'); bg.location = (100, 0)
    bg.inputs['Strength'].default_value = 1.0
    env = nt.nodes.new('ShaderNodeTexEnvironment'); env.location = (-250, 0)
    env.image = C.load_image(EQUIRECT_NAME, 'sRGB')
    env.interpolation = 'Linear'
    nt.links.new(env.outputs['Color'], bg.inputs['Color'])
    nt.links.new(bg.outputs['Background'], out.inputs['Surface'])
    bpy.context.scene.world = world
    return obj


# ---------------------------------------------------------------- previews
def _look(loc, yaw_deg, pitch_deg):
    y, p = math.radians(yaw_deg), math.radians(pitch_deg)
    d = (math.sin(y) * math.cos(p), math.cos(y) * math.cos(p), math.sin(p))
    return tuple(loc[i] + 100.0 * d[i] for i in range(3))


def _preview_scene():
    C.reset_scene()
    build_sky()
    ground_mat = C.pbr_material('Preview ground', base_color=(0.12, 0.12, 0.12), roughness=1.0)
    bpy.ops.mesh.primitive_circle_add(vertices=128, radius=3000.0, fill_type='NGON', location=(0, 0, 0))
    g = bpy.context.active_object
    g.name = 'Preview ground disc'
    g.data.materials.append(ground_mat)
    return g


def _write(path, a):
    a = np.ascontiguousarray(np.clip(a, 0, 1).astype(np.float32))
    import OpenImageIO as oiio
    b = oiio.ImageBuf(oiio.ImageSpec(a.shape[1], a.shape[0], a.shape[2], oiio.FLOAT))
    b.set_pixels(oiio.ROI(0, a.shape[1], 0, a.shape[0], 0, 1, 0, a.shape[2]), a)
    b.write(str(path), oiio.UINT8)


def _resize(a, w, h):
    import OpenImageIO as oiio
    a = np.ascontiguousarray(a.astype(np.float32))
    b = oiio.ImageBuf(oiio.ImageSpec(a.shape[1], a.shape[0], a.shape[2], oiio.FLOAT))
    b.set_pixels(oiio.ROI(0, a.shape[1], 0, a.shape[0], 0, 1, 0, a.shape[2]), a)
    r = oiio.ImageBufAlgo.resize(b, roi=oiio.ROI(0, w, 0, h, 0, 1, 0, a.shape[2]))
    return np.asarray(r.get_pixels(oiio.FLOAT))


def render_preview(path, *, view_transform=None, **kw):
    """common.render_preview, displayed through the sky's own view transform
    (DISPLAY_TRANSFORM unless given): same camera/sampling/denoise settings."""
    from mathutils import Vector
    scene = bpy.context.scene
    lens = kw.pop('lens', 50.0)
    resolution = kw.pop('resolution', (960, 540))
    samples = kw.pop('samples', 64)
    cam_loc, target = kw.pop('camera_location'), kw.pop('target')
    cam_data = bpy.data.cameras.new('_preview_cam'); cam_data.lens = lens; cam_data.clip_end = 20000
    cam = bpy.data.objects.new('_preview_cam', cam_data); scene.collection.objects.link(cam)
    cam.location = cam_loc
    cam.rotation_euler = (Vector(target) - Vector(cam_loc)).to_track_quat('-Z', 'Y').to_euler()
    prev_cam = scene.camera; scene.camera = cam
    scene.render.engine = 'CYCLES'
    C.enable_gpu()
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 6
    scene.render.resolution_x, scene.render.resolution_y = resolution
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    C.color_management(scene)
    scene.view_settings.view_transform = view_transform or DISPLAY_TRANSFORM
    scene.render.image_settings.file_format = 'PNG'
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    scene.camera = prev_cam
    bpy.data.objects.remove(cam); bpy.data.cameras.remove(cam_data)
    return Path(path)


def render_previews(outdir, samples=32, checks=True):
    """Render (a) hero, (b) portrait, (c) yaw +60 / -70, (d) pitch +45, (e) phone
    portrait and a photo comparison, through DISPLAY_TRANSFORM."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    ground = _preview_scene()
    hero = (0.0, 0.0, 1.6)
    shots = {
        'sky_a_hero': dict(camera_location=hero, target=_look(hero, 0, 4), lens=32, resolution=(960, 540)),
        'sky_b_portrait': dict(camera_location=(0, 0, 1.5), target=_look((0, 0, 1.5), 0, 4), lens=70,
                               resolution=(768, 1024)),
        'sky_c_yaw+60': dict(camera_location=hero, target=_look(hero, 60, 4), lens=32, resolution=(960, 540)),
        'sky_c_yaw-70': dict(camera_location=hero, target=_look(hero, -70, 4), lens=32, resolution=(960, 540)),
        'sky_d_pitch45': dict(camera_location=hero, target=_look(hero, 0, 45), lens=32, resolution=(960, 540)),
        # what a portrait phone sees on the site (web/main.js widens the vertical FOV to 70 deg)
        'sky_e_phone': dict(camera_location=hero, target=_look(hero, 0, 7.5), lens=25.7, resolution=(576, 1024)),
    }
    paths = {}
    for name, kw in shots.items():
        p = outdir / f'{name}.png'
        render_preview(p, samples=samples, **kw)
        paths[name] = p
    paths['compare'] = compare_with_photo(paths['sky_b_portrait'], outdir / 'sky_b_vs_photo.png')
    if checks:
        dome = bpy.data.objects[DOME_OBJECT_NAME]
        # world vs dome alignment (front and yaw +60): render the world alone
        dome.hide_render = True
        ground.hide_render = True
        for name in ('sky_a_hero', 'sky_c_yaw+60'):
            kw = dict(shots[name]); kw['resolution'] = (480, 270)
            p = outdir / f'check_world_{name}.png'
            render_preview(p, samples=8, **kw)
            paths['world_' + name] = p
        dome.hide_render = False
        for name in ('sky_a_hero', 'sky_c_yaw+60'):
            kw = dict(shots[name]); kw['resolution'] = (480, 270)
            p = outdir / f'check_dome_{name}.png'
            render_preview(p, samples=8, **kw)
            paths['dome_' + name] = p
        ground.hide_render = False
        # the dome must add no light: ground with the dome shown vs hidden
        kw = dict(camera_location=hero, target=_look(hero, 0, -20), lens=32, resolution=(320, 180))
        render_preview(outdir / 'check_ground_with_dome.png', samples=64, **dict(kw))
        dome.hide_render = True
        render_preview(outdir / 'check_ground_no_dome.png', samples=64, **dict(kw))
        dome.hide_render = False
    return paths


def compare_with_photo(portrait_png, out_png):
    """Side-by-side of preview (b) and the photo's sky at the same angular scale; prints band means."""
    b = C.read_image(portrait_png)[..., :3]
    ref, _valid = load_exemplar()          # clean sky pixels only (person/ground masked to black)
    h, w = b.shape[:2]
    f_b = 70.0 / 36.0 * h                          # px per rad (sensor fit = height)
    rows = np.arange(h)
    el_b = math.radians(4.0) + np.arctan((h / 2 - 0.5 - rows) / f_b)
    out = {}
    for name, (e0, e1) in {'top': (13.38, 16.68), 'mid': (10.09, 13.38), 'low': (7.02, 10.09)}.items():
        sel = (np.degrees(el_b) >= e0) & (np.degrees(el_b) < e1)
        out[name] = [int(round(x)) for x in b[sel].reshape(-1, 3).mean(0) * 255]
    print('preview (b) band means sRGB:', out)
    print('photo band means sRGB      : top (185,130,179) mid (204,131,172) low (227,143,169)')
    # photo rows 0..560 (sky) rescaled to the preview's angular scale
    s = f_b / PHOTO_F
    crop = ref[:560].astype(np.float32)
    pc = _resize(crop, int(round(1086 * s)), int(round(560 * s)))
    y_top = int(round(h / 2 - 0.5 - f_b * math.tan(PHOTO_HY / PHOTO_F - math.radians(4.0))))
    canvas = np.full((h, w * 2 + 16, 3), 0.08, np.float32)
    canvas[:, :w] = b
    x0 = (pc.shape[1] - w) // 2
    seg = pc[:, x0:x0 + w]
    y0 = max(0, y_top)
    canvas[y0:y0 + seg.shape[0], w + 16:w + 16 + seg.shape[1]] = seg[:h - y0]
    _write(out_png, canvas)
    SKY_INFO['preview_b_band_means'] = out
    return Path(out_png)


def _main():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--preview', default=None)
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--samples', type=int, default=32)
    ap.add_argument('--no-checks', action='store_true')
    a = ap.parse_args(argv)
    t = time.time()
    generate_textures(force=a.force)
    print(f'textures ready in {time.time() - t:.1f}s', SKY_INFO)
    if a.preview:
        paths = render_previews(a.preview, samples=a.samples, checks=not a.no_checks)
        for k, v in paths.items():
            print('PREVIEW', k, v)


if __name__ == '__main__':
    _main()
