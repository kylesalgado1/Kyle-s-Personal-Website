"""Procedural California hillside-subdivision houses (1990s-2000s) and street props.

Everything is scripted geometry plus numpy-painted tiling textures, built to the
conventions in ``common.py`` (metres, Z up, fronts face -Y, world-scale UVs,
single-Principled glTF-safe materials, per-vertex FLOAT_COLOR ``tint``).

API (importable inside any Blender session; no import-time side effects)
-----------------------------------------------------------------------
    STYLES: list[str]
    make_house(style, seed, lod='near', *, driveway=False) -> bpy.types.Mesh
    make_prop(kind, seed=0, **kw) -> bpy.types.Mesh
    house_materials() -> dict[str, bpy.types.Material]

Standalone previews:
    Blender -b --factory-startup --python houses.py -- --preview <outdir>

Notes
-----
* Meshes contain only tris and quads (n-gons are ear-clipped in _MB.build) so the glTF exporter
  can write TANGENT for the normal-mapped materials (tile, shingle, siding, garage, block).
* z = 0 is the finished floor. Below a thin concrete strip (STEM_TOP..GRADE) the skirt down to
  z = -3 is a stem wall painted to match the body, so houses seated on the highest ground under
  their footprint read like real hillside houses on the downhill side, not like boxes on plinths.
* Tile-roofed houses get a dark (stained or shaded body-colour) fascia, some front tile gables
  and, on 2-story Mediterranean fronts, a ground-floor tile 'eyebrow' roof (layered tile look).
"""
from __future__ import annotations

import math
import sys
import zlib

import bpy
import numpy as np

sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))   # this folder (copies stay self-contained)
import common as C  # noqa: E402

STYLES = ['mediterranean_2story', 'sided_2story', 'ranch_1story', 'mediterranean_1story']
PROP_KINDS = ['streetlight', 'chainlink_fence', 'wood_fence', 'retaining_wall', 'utility_pole']
LODS = ('near', 'mid', 'far', 'xfar')   # xfar: massing + flat window quads (hillside rows, > XFAR_DIST)

Z = np.array([0.0, 0.0, 1.0])
XA = np.array([1.0, 0.0, 0.0])
YA = np.array([0.0, 1.0, 0.0])

# material key -> Blender material name
MAT_NAMES = {
    'stucco': 'House stucco', 'siding': 'House siding', 'tile': 'House roof tile',
    'shingle': 'House roof shingle', 'trim': 'House trim', 'glass': 'House window glass',
    'lit': 'House window lit', 'door': 'House door', 'garage': 'House garage door',
    'concrete': 'House concrete', 'metal': 'House metal',
    'pmetal': 'Prop metal', 'chain': 'Prop chainlink', 'wood': 'Prop wood', 'block': 'Prop block',
}
HOUSE_KEYS = ['stucco', 'siding', 'tile', 'shingle', 'trim', 'glass', 'lit', 'door', 'garage',
              'concrete', 'metal']
PROP_KEYS = ['pmetal', 'chain', 'wood', 'block']
# world size (metres) covered by one repeat of each tiling texture
TILE = {'stucco': 5.0, 'siding': 1.8, 'tile': 3.6, 'shingle': 2.0, 'trim': 1.0, 'concrete': 3.0,
        'metal': 1.0, 'glass': 1.0, 'lit': 1.0, 'door': 1.0, 'garage': 1.0,
        'pmetal': 1.0, 'chain': 0.5, 'wood': 2.0, 'block': 1.6}
# approximate sRGB mean of each texture (tints are computed against these)
TEX_MEAN = {'stucco': 0.855, 'siding': 0.84, 'trim': 0.90, 'garage': 0.86, 'door': 0.80,
            'concrete': 0.585, 'tile': 1.0, 'shingle': 0.567, 'pmetal': 0.62, 'chain': 1.0,
            'wood': 0.66, 'block': 0.62}

FASCIA = 0.22          # fascia board height (soffit sits at the wall plate height H)
H1 = 2.85              # one-story plate height (soffit level)
H2 = 5.75              # two-story plate height  -> fascia top ~5.97 m
FLOOR2 = 3.0           # second floor level
SKIRT = -3.0           # foundation skirt bottom
GRADE = 0.12           # top of the exposed concrete foundation strip
PENT_FASCIA = 0.16     # fascia of the ground-floor tile skirt roof on Mediterranean fronts
STEM_TOP = -0.10       # below this the skirt is a painted stem wall (hillside lots), not bare concrete


# =============================================================================== utilities
def _rng(*keys):
    return np.random.default_rng([int(k) & 0xFFFFFFFF for k in keys])


def _sid(text: str) -> int:
    return zlib.crc32(text.encode('utf-8'))


def _ss(a, b, x):
    t = np.clip((np.asarray(x, np.float64) - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _lin(srgb):
    return np.asarray(C.srgb_to_linear(np.asarray(srgb, np.float64)), np.float64)


def _tint(srgb_target, mat):
    """Linear multiplier so that texture(mean) x tint ~= target sRGB colour."""
    t = _lin(srgb_target) / _lin(TEX_MEAN.get(mat, 1.0))
    return np.clip(t, 0.0, 1.0)


def _unit(v):
    v = np.asarray(v, np.float64)
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


# =============================================================================== textures
def _norm01(a):
    a = a - a.mean()
    s = a.std()
    return a / s if s > 1e-9 else a


def _stretch_noise(n, gy, gx, seed, octaves=3):
    """Tileable noise elongated along the axis with fewer grid cells."""
    r = np.random.default_rng(seed)
    out = np.zeros((n, n))
    amp = 1.0
    for o in range(octaves):
        g = r.random((gy * 2 ** o, gx * 2 ** o))
        out += amp * C._bicubic_wrap(g, n, n)
        amp *= 0.5
    return _norm01(out)


def _white(n, seed, sigma=0.0):
    r = np.random.default_rng(seed)
    w = r.random((n, n))
    if sigma > 0:
        w = C.gaussian_blur_wrap(w, sigma)
    return _norm01(w)


def _tex_stucco():
    n = 1024
    # 5 m tile: broad patchiness (re-coats, sun fade) that does not visibly repeat on one wall
    low = _norm01(C.fbm_tileable((n, n), octaves=4, base_freq=3, persistence=0.55, seed=101))
    mid = C.fbm_tileable((n, n), octaves=3, base_freq=72, persistence=0.55, seed=102)
    lace = _ss(0.52, 0.60, mid)
    fine = _white(n, 103, 0.8)
    alb = 0.86 + 0.026 * low + 0.022 * (lace - lace.mean()) + 0.008 * fine
    rgb = alb[..., None] * np.array([1.0, 0.996, 0.988])
    return {'house_stucco.png': rgb}


def _tex_siding():
    n = 1024
    tile = TILE['siding']
    expo = tile / 10.0
    rows = (np.arange(n) + 0.5) / n
    zl = (1.0 - rows) * tile                      # metres up from tile bottom
    t = (zl / expo) % 1.0                         # 0 at board butt (bottom), 1 at top
    course = np.floor(zl / expo).astype(int)
    T = np.broadcast_to(t[:, None], (n, n))
    grain = _stretch_noise(n, 96, 5, 111, 3)      # many rows, few columns: grain runs along x
    shade = 1.0 - 0.42 * _ss(0.80, 1.0, T) - 0.06 * _ss(0.0, 0.08, 0.08 - T)
    alb = 0.88 * shade + 0.015 * grain
    # a butt joint in about half of the courses
    r = np.random.default_rng(112)
    xs = (np.arange(n) + 0.5) / n * tile
    for c in range(10):
        if r.random() < 0.5:
            x0 = r.random() * tile
            d = np.abs(((xs - x0 + tile / 2) % tile) - tile / 2)
            m = (course[:, None] == c) & (d[None, :] < 0.0025)
            alb = np.where(m, alb * 0.55, alb)
    rgb = alb[..., None] * np.array([1.0, 0.997, 0.99])
    h = (1.0 - T) * 0.010 + 0.0003 * grain     # metres
    nrm = C.height_to_normal(h, strength=n / tile)
    return {'house_siding.png': rgb, 'house_siding_n.png': nrm}


def _tex_roof_tile():
    """Two-piece/S-tile terracotta courses: 12 columns x 12 courses over 3.6 m.

    Sun-faded California clay tile: the dominant cue from 50-150 m is the continuous down-slope
    striping (bleached caps, shadowed pans), then the course butt lines; per-tile colour varies
    only gently, with broad weathering patches across the roof.
    """
    n = 1024
    tile = TILE['tile']
    k = 12
    xs = (np.arange(n) + 0.5) / n * k
    ys = (1.0 - (np.arange(n) + 0.5) / n) * k      # up-slope, 0 at bottom row
    X, Y = np.meshgrid(xs, ys)
    col = np.floor(X).astype(int) % k
    crs = np.floor(Y).astype(int) % k
    s = X % 1.0                                     # across tile
    t = Y % 1.0                                     # 0 butt .. 1 top of course
    prof = _tile_profile(s)
    ramp = (1.0 - t)
    h = 0.075 * prof + 0.016 * ramp + 0.004 * _ss(0.0, 0.05, t)
    r = np.random.default_rng(121)
    # per-tile multiplier (linear-ish in sRGB): mostly the same faded orange
    pal = np.ones((k, k, 3))
    for j in range(k):
        for i in range(k):
            u = r.random()
            if u < 0.07:
                c = np.array([0.90, 0.80, 0.78])          # darker flashed tile
            elif u < 0.19:
                c = np.array([0.98, 0.93, 0.92])          # slightly redder
            elif u < 0.31:
                c = np.array([1.02, 1.04, 1.07])          # bleached
            else:
                c = np.ones(3)
            pal[j, i] = c * r.normal(1.0, 0.03)
    base = np.array([0.95, 0.645, 0.51])
    rgb = base * pal[crs, col]
    # each tile a little lighter toward its exposed (lower) end, where it dries fastest
    rgb = rgb * (1.0 + 0.035 * (0.5 - t))[..., None]
    mott = _norm01(C.fbm_tileable((n, n), octaves=5, base_freq=24, persistence=0.6, seed=122))
    blot = _norm01(C.fbm_tileable((n, n), octaves=3, base_freq=3, persistence=0.5, seed=123))
    rgb = rgb * (1.0 + 0.03 * mott[..., None] + 0.045 * blot[..., None])
    # sky occlusion: pans sit between caps; the next course's butt shades the top of each tile
    ao = 0.64 + 0.36 * prof ** 0.8
    ao *= 1.0 - 0.42 * _ss(0.84, 1.0, t) * (1.0 - prof) ** 0.5
    ao *= 1.0 - 0.14 * _ss(0.90, 1.0, t)
    rgb = rgb * ao[..., None]
    # bleached, desaturated cap crests; grime runs down the pans
    bleach = (_ss(0.55, 1.0, prof) * 0.10)[..., None]
    grey = rgb.mean(-1, keepdims=True)
    rgb = rgb * (1 - bleach) + (grey * 1.08) * bleach
    streak = np.clip(_stretch_noise(n, 6, 160, 125, 2), 0, None)
    rgb = rgb * (1.0 - 0.07 * streak * (1 - prof))[..., None] * np.array([1.0, 0.985, 0.97])
    nrm = C.height_to_normal(h, strength=n / tile)
    return {'house_roof_tile.png': np.clip(rgb, 0, 1), 'house_roof_tile_n.png': nrm}


def _tile_profile(s):
    """S-tile cross profile in 0..1 over one tile width (cap/crest near s=0.28)."""
    p = 0.5 + 0.5 * np.cos(2 * np.pi * (np.asarray(s) - 0.28))
    return p ** 0.75


def _tex_shingle():
    """Laminated architectural shingles: 14 courses of 143 mm over 2.0 m."""
    n = 1024
    tile = TILE['shingle']
    k = 14
    r = np.random.default_rng(131)
    xs = (np.arange(n) + 0.5) / n * tile
    ys = (1.0 - (np.arange(n) + 0.5) / n) * k
    crs = np.floor(ys).astype(int)
    t = ys % 1.0
    lum = np.zeros((n, n))
    hue = np.zeros((n, n))
    hgt = np.zeros((n, n))
    for c in range(k):
        rows = np.where(crs == c)[0]
        if len(rows) == 0:
            continue
        # random tab layout along the course (wraps)
        edges = [0.0]
        while edges[-1] < tile:
            edges.append(edges[-1] + r.uniform(0.10, 0.34))
        edges = np.array(edges) * tile / edges[-1]
        off = r.random() * tile
        xx = (xs + off) % tile
        seg = np.searchsorted(edges, xx, side='right') - 1
        nseg = len(edges) - 1
        tab_shade = r.normal(1.0, 0.06, nseg)
        tab_hue = r.normal(0.0, 0.035, nseg)          # blended granules: warmer / cooler tabs
        is_gap = r.random(nseg) < 0.38
        gap_h = r.uniform(0.25, 0.7, nseg)
        tt = t[rows][:, None]
        gap = is_gap[seg][None, :] & (tt < gap_h[seg][None, :])
        shade = np.where(gap, 0.80, tab_shade[seg][None, :])
        thick = np.where(gap, 0.4, 1.0)
        lum[rows] = shade
        hue[rows] = np.broadcast_to(tab_hue[seg][None, :], (len(rows), n))
        hgt[rows] = thick * 0.004 + (1.0 - tt) * 0.003
    T = t[:, None]
    lum = lum * (1.0 - 0.32 * _ss(0.90, 1.0, T))          # shadow line under the next course
    gran = _white(n, 132, 0.45)
    gran2 = _white(n, 133, 0.0)
    lum = lum * (1.0 + 0.07 * gran + 0.04 * gran2)
    # broad weathering / algae-free fading patches across the field
    lum = lum * (1.0 + 0.03 * _norm01(C.fbm_tileable((n, n), octaves=3, base_freq=3, seed=135)))
    base = 0.60
    rgb = base * lum[..., None] * np.stack([1.0 + hue, np.ones_like(hue), 1.0 - hue], -1)
    # coloured granules (brownish / bluish speckle)
    sp = np.random.default_rng(134).random((n, n))
    rgb[sp > 0.985] *= np.array([1.15, 1.0, 0.85])
    rgb[sp < 0.015] *= np.array([0.85, 0.95, 1.12])
    nrm = C.height_to_normal(hgt, strength=n / tile)
    return {'house_roof_shingle.png': np.clip(rgb, 0, 1), 'house_roof_shingle_n.png': nrm}


def _tex_trim():
    n = 512
    g = _stretch_noise(n, 4, 64, 141, 3).T
    alb = 0.90 + 0.008 * g + 0.006 * _white(n, 142, 0.6)
    return {'house_trim.png': alb[..., None] * np.array([1.0, 0.998, 0.992])}


def _tex_concrete():
    n = 1024
    a = _norm01(C.fbm_tileable((n, n), octaves=5, base_freq=4, persistence=0.55, seed=151))
    b = _norm01(C.fbm_tileable((n, n), octaves=3, base_freq=24, persistence=0.5, seed=152))
    sp = _white(n, 153, 1.6)
    alb = 0.60 + 0.03 * a + 0.012 * b + 0.012 * sp
    stain = _ss(0.9, 1.6, _norm01(C.fbm_tileable((n, n), octaves=4, base_freq=5, seed=154)))
    alb = alb * (1.0 - 0.12 * stain)
    return {'house_concrete.png': alb[..., None] * np.array([1.0, 0.99, 0.965])}


def _tex_garage():
    """One 8-ft (2.44 m) wide x 7-ft (2.13 m) tall run of a raised-panel sectional door."""
    n = 1024
    u = (np.arange(n) + 0.5) / n * 2.44
    v = (1.0 - (np.arange(n) + 0.5) / n) * 2.13
    U, V = np.meshgrid(u, v)
    sec = 2.13 / 4
    pu = U % 0.61
    pv = V % sec
    du = np.minimum(pu - 0.06, 0.55 - pu)
    dv = np.minimum(pv - 0.085, sec - 0.085 - pv)
    d = np.minimum(du, dv)
    panel = _ss(0.0, 0.028, d)
    groove = np.minimum(pv, sec - pv)
    hgt = 0.006 * panel - 0.006 * (1.0 - _ss(0.0, 0.008, groove))
    grain = _stretch_noise(n, 6, 80, 161, 2).T
    hgt = hgt + 0.00025 * grain
    ao = 1.0 - 0.5 * (1.0 - _ss(0.0, 0.012, groove))
    ao *= 1.0 - 0.10 * (_ss(-0.004, 0.0, d) - _ss(0.0, 0.03, d)).clip(0, 1)
    alb = 0.88 * ao + 0.01 * grain
    nrm = C.height_to_normal(hgt, strength=n / 2.3)
    return {'house_garage.png': alb[..., None] * np.array([1.0, 0.996, 0.99]),
            'house_garage_n.png': nrm}


def _tex_door():
    """Six-panel entry door, 0.91 x 2.03 m mapped to 0..1."""
    w, h = 512, 1024
    u = (np.arange(w) + 0.5) / w * 0.91
    v = (1.0 - (np.arange(h) + 0.5) / h) * 2.03
    U, V = np.meshgrid(u, v)
    panels = [(0.12, 0.43, 0.24, 0.80), (0.48, 0.79, 0.24, 0.80),
              (0.12, 0.43, 1.00, 1.62), (0.48, 0.79, 1.00, 1.62),
              (0.12, 0.43, 1.74, 1.91), (0.48, 0.79, 1.74, 1.91)]
    hgt = np.zeros_like(U)
    ao = np.ones_like(U)
    for (a, b, c, d) in panels:
        dd = np.minimum(np.minimum(U - a, b - U), np.minimum(V - c, d - V))
        inside = dd > 0
        hgt = np.where(inside, -0.008 + 0.008 * _ss(0.0, 0.035, dd), hgt)
        ao = np.where(inside, ao * (0.78 + 0.22 * _ss(0.0, 0.02, dd)), ao)
    gr = np.random.default_rng(172).random((64, 4))
    grain = _norm01(C._bicubic_wrap(gr, h, w))
    alb = 0.82 * ao + 0.025 * grain
    # knob / deadbolt
    kn = ((U - 0.83) ** 2 + (V - 0.95) ** 2) < 0.03 ** 2
    alb = np.where(kn, 0.55, alb)
    return {'house_door.png': alb[..., None] * np.array([1.0, 0.99, 0.975])}


def _tex_galv():
    n = 512
    r = np.random.default_rng(181)
    g = 22
    pts = r.random((g, g, 2))
    val = r.normal(0, 1, (g, g))
    ys, xs = np.meshgrid((np.arange(n) + 0.5) / n * g, (np.arange(n) + 0.5) / n * g, indexing='ij')
    best = np.full((n, n), 1e9)
    sp = np.zeros((n, n))
    iy = np.floor(ys).astype(int)
    ix = np.floor(xs).astype(int)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            cy = (iy + dy) % g
            cx = (ix + dx) % g
            px = ix + dx + pts[cy, cx, 0]
            py = iy + dy + pts[cy, cx, 1]
            d = (xs - px) ** 2 + (ys - py) ** 2
            m = d < best
            best = np.where(m, d, best)
            sp = np.where(m, val[cy, cx], sp)
    streak = _stretch_noise(n, 3, 40, 182, 3)
    blot = _norm01(C.fbm_tileable((n, n), octaves=4, base_freq=4, seed=183))
    alb = 0.62 + 0.018 * sp + 0.02 * streak - 0.04 * _ss(0.5, 1.8, blot)
    return {'prop_galv.png': alb[..., None] * np.array([1.0, 0.995, 0.985])}


def _tex_chainlink():
    n = 1024
    tile = TILE['chain']
    per = 7
    sd = tile / per
    x = (np.arange(n) + 0.5) / n * tile
    y = (1.0 - (np.arange(n) + 0.5) / n) * tile
    X, Y = np.meshgrid(x, y)
    f1 = (X + Y) / sd
    f2 = (X - Y) / sd
    d1 = np.abs((f1 % 1.0) - 0.5) * sd / math.sqrt(2)
    d2 = np.abs((f2 % 1.0) - 0.5) * sd / math.sqrt(2)
    rad = 0.0024
    d = np.minimum(d1, d2)
    px = tile / n
    alpha = _ss(rad + px, rad - px, d)
    shade = np.sqrt(np.clip(1.0 - (d / rad) ** 2, 0, 1))
    # over/under weave: brighten the wire that is on top at each crossing
    weave = 0.5 + 0.5 * np.sin(np.pi * (np.floor(f1) + np.floor(f2)))
    c = 0.38 + 0.36 * shade + 0.04 * weave
    rgb = np.where(alpha[..., None] > 0.01, c[..., None], 0.6) * np.array([1.0, 1.0, 0.99])
    return {'prop_chainlink.png': np.dstack([rgb, alpha])}


def _tex_wood():
    n = 1024
    gr = np.random.default_rng(191)
    out = np.zeros((n, n))
    amp = 1.0
    for o in range(4):
        g = gr.random((3 * 2 ** o, 90 * 2 ** o))
        out += amp * C._bicubic_wrap(g, n, n)
        amp *= 0.55
    grain = _norm01(out)
    fine = _white(n, 192, 1.5)
    weather = _norm01(C.fbm_tileable((n, n), octaves=4, base_freq=3, seed=193))
    alb = 0.66 + 0.06 * grain + 0.02 * fine + 0.03 * weather
    # a few knots
    yy, xx = np.meshgrid(np.arange(n), np.arange(n), indexing='ij')
    for _ in range(6):
        cx, cy = gr.random(2) * n
        rx, ry = gr.uniform(6, 12), gr.uniform(10, 22)
        dx = np.minimum(np.abs(xx - cx), n - np.abs(xx - cx))
        dy = np.minimum(np.abs(yy - cy), n - np.abs(yy - cy))
        k = np.exp(-((dx / rx) ** 2 + (dy / ry) ** 2))
        alb = alb * (1.0 - 0.35 * k)
    return {'prop_wood.png': alb[..., None] * np.array([1.0, 0.95, 0.88])}


def _tex_block():
    n = 512
    tile = TILE['block']
    x = (np.arange(n) + 0.5) / n * tile
    y = (1.0 - (np.arange(n) + 0.5) / n) * tile
    X, Y = np.meshgrid(x, y)
    row = np.floor(Y / 0.2).astype(int)
    xo = (X + 0.2 * (row % 2)) % tile
    colx = np.floor(xo / 0.4).astype(int)
    bu = xo % 0.4
    bv = Y % 0.2
    edge = np.minimum(np.minimum(bu, 0.4 - bu), np.minimum(bv, 0.2 - bv))
    mortar = edge < 0.005
    r = np.random.default_rng(201)
    shade = r.normal(1.0, 0.05, (8, 4))
    rough = _norm01(C.fbm_tileable((n, n), octaves=4, base_freq=16, persistence=0.55, seed=202))
    ridges = np.abs(_norm01(C.fbm_tileable((n, n), octaves=4, base_freq=10, seed=203)))
    hgt = np.where(mortar, -0.012, 0.004 * rough - 0.003 * ridges + 0.004 * _ss(0.004, 0.02, edge))
    alb = 0.62 * shade[row % 8, colx % 4] * (1.0 + 0.07 * rough)
    alb = np.where(mortar, 0.48, alb)
    rgb = alb[..., None] * np.array([1.0, 0.95, 0.86])
    nrm = C.height_to_normal(hgt, strength=n / tile)
    return {'prop_block.png': np.clip(rgb, 0, 1), 'prop_block_n.png': nrm}


_TEX_FUNCS = {
    'house_stucco.png': _tex_stucco, 'house_siding.png': _tex_siding,
    'house_roof_tile.png': _tex_roof_tile, 'house_roof_shingle.png': _tex_shingle,
    'house_trim.png': _tex_trim, 'house_concrete.png': _tex_concrete,
    'house_garage.png': _tex_garage, 'house_door.png': _tex_door,
    'prop_galv.png': _tex_galv, 'prop_chainlink.png': _tex_chainlink,
    'prop_wood.png': _tex_wood, 'prop_block.png': _tex_block,
}


def ensure_textures(force: bool = False, names=None) -> None:
    """Generate the house_/prop_ textures that are missing (all of them with force=True)."""
    done = set()
    for name, fn in _TEX_FUNCS.items():
        if names is not None and name not in names:
            continue
        if fn in done:
            continue
        if not force and C.tex_path(name).exists():
            continue
        for fname, arr in fn().items():
            C.save_image(fname, arr)
        done.add(fn)


# =============================================================================== materials
def _material_specs():
    return {
        'stucco': dict(base_color_tex='house_stucco.png', roughness=0.93),
        'siding': dict(base_color_tex='house_siding.png', normal_tex='house_siding_n.png',
                       normal_strength=1.0, roughness=0.78),
        'tile': dict(base_color_tex='house_roof_tile.png', normal_tex='house_roof_tile_n.png',
                     normal_strength=1.0, roughness=0.72),
        'shingle': dict(base_color_tex='house_roof_shingle.png', normal_tex='house_roof_shingle_n.png',
                        normal_strength=1.0, roughness=0.92),
        'trim': dict(base_color_tex='house_trim.png', roughness=0.62),
        'glass': dict(base_color=(1.0, 1.0, 1.0), roughness=0.06, specular=0.5),
        'lit': dict(base_color=(1.0, 1.0, 1.0), roughness=0.35, emission_color=(1.0, 0.68, 0.40),
                    emission_strength=0.42),
        'door': dict(base_color_tex='house_door.png', roughness=0.55),
        'garage': dict(base_color_tex='house_garage.png', normal_tex='house_garage_n.png',
                       normal_strength=1.0, roughness=0.62),
        'concrete': dict(base_color_tex='house_concrete.png', roughness=0.9),
        'metal': dict(base_color=(1.0, 1.0, 1.0), roughness=0.45),
        'pmetal': dict(base_color_tex='prop_galv.png', roughness=0.5, metallic=0.75),
        'chain': dict(base_color_tex='prop_chainlink.png', alpha_clip=True, double_sided=True,
                      roughness=0.5, metallic=0.6),
        'wood': dict(base_color_tex='prop_wood.png', roughness=0.88),
        'block': dict(base_color_tex='prop_block.png', normal_tex='prop_block_n.png',
                      normal_strength=1.0, roughness=0.92),
    }


def _materials(keys) -> dict:
    specs = _material_specs()
    need_tex = []
    for k in keys:
        for f in ('base_color_tex', 'normal_tex'):
            if f in specs[k]:
                need_tex.append(specs[k][f])
    missing = [t for t in need_tex if not C.tex_path(t).exists()]
    if missing:
        gen = set()
        for t in missing:
            src = t.replace('_n.png', '.png')
            gen.add(src if src in _TEX_FUNCS else t)
        ensure_textures(force=True, names=gen)
    out = {}
    for k in keys:
        name = MAT_NAMES[k]
        mat = bpy.data.materials.get(name)
        if mat is None or mat.get('houses_mat') != 7:
            mat = C.pbr_material(name, vertex_color='tint', **specs[k])
            mat['houses_mat'] = 7
        out[name] = mat
    return out


def house_materials() -> dict:
    """All shared house materials, keyed by material name (idempotent)."""
    return _materials(HOUSE_KEYS)


def prop_materials() -> dict:
    return _materials(PROP_KEYS)


# =============================================================================== mesh builder
class _MB:
    """Accumulates polygons with per-vertex tint and per-corner world-scale UVs."""

    def __init__(self, seed=0):
        self.V = []
        self.T = []
        self.F = []
        self.FUV = []
        self.FM = []
        self.FS = []
        self.nv = 0
        r = _rng(seed, 99)
        self.off = {k: np.array([r.random(), r.random()]) for k in TILE}
        for k in ('tile', 'shingle'):
            self.off[k][1] = 0.0
        for k in ('garage', 'door', 'lit', 'glass'):
            self.off[k][:] = 0.0

    # -- low level
    def _tints(self, tint, P):
        if callable(tint):
            t = np.asarray(tint(P), np.float64)
        else:
            t = np.broadcast_to(np.asarray(tint, np.float64), (len(P), 3))
        return np.clip(t, 0.0, 1.0)

    def _uv(self, P, mat, n, origin=None, axes=None):
        if axes is None:
            u = np.cross(Z, n)
            if np.linalg.norm(u) < 1e-6:
                u = XA.copy()
            u = _unit(u)
            v = np.cross(n, u)
        else:
            u, v = axes
        o = np.zeros(3) if origin is None else np.asarray(origin, np.float64)
        d = P - o
        t = TILE[mat]
        return np.stack([d @ u, d @ v], 1) / t + self.off[mat]

    def poly(self, pts, mat, tint, normal=None, *, uv=None, origin=None, axes=None, smooth=False):
        P = np.asarray(pts, np.float64)
        if len(P) < 3:
            return
        a = 0.5 * np.sum(np.cross(P, np.roll(P, -1, axis=0)), axis=0)
        area = np.linalg.norm(a)
        if area < 1e-6:
            return
        n = a / area
        if normal is not None and np.dot(n, normal) < 0:
            P = P[::-1].copy()
            n = -n
            if uv is not None:
                uv = np.asarray(uv)[::-1]
        if uv is None:
            uv = self._uv(P, mat, n, origin, axes)
        k = len(P)
        self.V.append(P)
        self.T.append(self._tints(tint, P))
        self.F.append(tuple(range(self.nv, self.nv + k)))
        self.FUV.append(np.asarray(uv, np.float64))
        self.FM.append(mat)
        self.FS.append(bool(smooth))
        self.nv += k

    def grid(self, P, mat, tint, faces, uvs, normals, smooth=True):
        """Shared-vertex patch: P (n,3); faces list of index tuples into P; uvs per face corner
        list; normals: intended normal per face (or None)."""
        P = np.asarray(P, np.float64)
        base = self.nv
        self.V.append(P)
        self.T.append(self._tints(tint, P))
        self.nv += len(P)
        for f, uv, nn in zip(faces, uvs, normals):
            f = list(f)
            uv = np.asarray(uv, np.float64)
            if nn is not None:
                Q = P[f]
                a = 0.5 * np.sum(np.cross(Q, np.roll(Q, -1, axis=0)), axis=0)
                if np.linalg.norm(a) < 1e-9:
                    continue
                if np.dot(a, nn) < 0:
                    f = f[::-1]
                    uv = uv[::-1]
            self.F.append(tuple(base + i for i in f))
            self.FUV.append(uv)
            self.FM.append(mat)
            self.FS.append(bool(smooth))

    # -- primitives
    def box(self, x0, x1, y0, y1, z0, z1, mat, tint, skip=(), smooth=False):
        c = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
             (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
        c = np.array(c, np.float64)
        faces = {'-z': ([0, 3, 2, 1], -Z), '+z': ([4, 5, 6, 7], Z), '-y': ([0, 1, 5, 4], -YA),
                 '+y': ([2, 3, 7, 6], YA), '-x': ([3, 0, 4, 7], -XA), '+x': ([1, 2, 6, 5], XA)}
        for k, (idx, nn) in faces.items():
            if k in skip:
                continue
            self.poly(c[idx], mat, tint, nn)

    def obox(self, center, ax, ay, az, hx, hy, hz, mat, tint, skip=()):
        """Oriented box; faces named like box()."""
        ctr = np.asarray(center, np.float64)
        ax, ay, az = _unit(ax), _unit(ay), _unit(az)
        sg = [(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
              (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]
        c = np.array([ctr + sx * hx * ax + sy * hy * ay + sz * hz * az for sx, sy, sz in sg])
        faces = {'-z': ([0, 3, 2, 1], -az), '+z': ([4, 5, 6, 7], az), '-y': ([0, 1, 5, 4], -ay),
                 '+y': ([2, 3, 7, 6], ay), '-x': ([3, 0, 4, 7], -ax), '+x': ([1, 2, 6, 5], ax)}
        for k, (idx, nn) in faces.items():
            if k in skip:
                continue
            self.poly(c[idx], mat, tint, nn)

    def tube(self, path, radii, nseg, mat, tint, *, cap0=True, cap1=True, smooth=True,
             angle0=0.0, up=None, scale_b=1.0):
        path = np.asarray(path, np.float64)
        k = len(path)
        radii = np.broadcast_to(np.asarray(radii, np.float64), (k,))
        T = np.gradient(path, axis=0) if k > 2 else np.repeat((path[1:] - path[:1]), 2, 0)
        T = T / np.linalg.norm(T, axis=1, keepdims=True)
        ref = np.asarray(up, np.float64) if up is not None else (Z if abs(T[0] @ Z) < 0.9 else XA)
        Nf = []
        nprev = _unit(ref - (ref @ T[0]) * T[0])
        for i in range(k):
            nn = nprev - (nprev @ T[i]) * T[i]
            nn = _unit(nn)
            Nf.append(nn)
            nprev = nn
        Nf = np.array(Nf)
        Bf = np.cross(T, Nf)
        ang = angle0 + 2 * np.pi * np.arange(nseg) / nseg
        P = np.zeros((k, nseg, 3))
        for i in range(k):
            P[i] = path[i] + radii[i] * (np.cos(ang)[:, None] * Nf[i] + scale_b * np.sin(ang)[:, None] * Bf[i])
        flat = P.reshape(-1, 3)
        seglen = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
        circ = 2 * np.pi * float(np.mean(radii))
        tl = TILE[mat]
        faces, uvs, nrm = [], [], []
        for i in range(k - 1):
            for j in range(nseg):
                j2 = (j + 1) % nseg
                f = [i * nseg + j, i * nseg + j2, (i + 1) * nseg + j2, (i + 1) * nseg + j]
                u0 = j / nseg * circ / tl
                u1 = (j + 1) / nseg * circ / tl
                v0 = seglen[i] / tl
                v1 = seglen[i + 1] / tl
                faces.append(f)
                uvs.append([(u0, v0), (u1, v0), (u1, v1), (u0, v1)])
                mid = flat[f].mean(0)
                cen = 0.5 * (path[i] + path[i + 1])
                nrm.append(mid - cen)
        self.grid(flat, mat, tint, faces, [np.array(u) + self.off[mat] for u in uvs], nrm, smooth=smooth)
        if cap0:
            self.poly(P[0], mat, tint, -T[0])
        if cap1:
            self.poly(P[-1], mat, tint, T[-1])

    def sweep(self, p0, p1, up, profile, mat, tint, *, closed=True, caps=True, uv_around=None,
              smooth=False):
        """Extrude a 2-D profile [(side, up), ...] along the segment p0->p1."""
        p0 = np.asarray(p0, np.float64)
        p1 = np.asarray(p1, np.float64)
        d = p1 - p0
        L = np.linalg.norm(d)
        if L < 1e-6:
            return
        t = d / L
        upv = _unit(np.asarray(up, np.float64) - (np.asarray(up) @ t) * t)
        side = np.cross(t, upv)
        prof = np.asarray(profile, np.float64)
        m = len(prof)
        A = p0 + prof[:, 0:1] * side + prof[:, 1:2] * upv
        B = A + d
        P = np.concatenate([A, B])
        cen = prof.mean(0)
        faces, uvs, nrm = [], [], []
        acc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(prof, axis=0), axis=1))])
        tl = TILE[mat]
        rng_ = range(m) if closed else range(m - 1)
        for i in rng_:
            i2 = (i + 1) % m
            faces.append([i, i2, m + i2, m + i])
            if uv_around is not None:
                ua, ub = uv_around(i, i2, acc)
            else:
                ua = acc[i] / tl
                ub = (acc[i] + np.linalg.norm(prof[i2] - prof[i])) / tl
            uvs.append(np.array([(ua, 0), (ub, 0), (ub, L / tl), (ua, L / tl)]) + self.off[mat])
            mid = 0.5 * (prof[i] + prof[i2])
            seg = prof[i2] - prof[i]
            nn2 = np.array([seg[1], -seg[0]])
            if np.dot(nn2, mid - cen) < 0:
                nn2 = -nn2
            nrm.append(nn2[0] * side + nn2[1] * upv)
        self.grid(P, mat, tint, faces, uvs, nrm, smooth=smooth)
        if caps and closed:
            self.poly(A, mat, tint, -t)
            self.poly(B, mat, tint, t)

    # -- output
    def build(self, name, order):
        mats_all = house_materials() if any(k in HOUSE_KEYS for k in set(self.FM)) else {}
        if any(k in PROP_KEYS for k in set(self.FM)):
            mats_all.update(prop_materials())
        used = [k for k in order if k in set(self.FM)]
        idx = {k: i for i, k in enumerate(used)}
        verts = np.concatenate(self.V) if self.V else np.zeros((0, 3))
        tints = np.concatenate(self.T) if self.T else np.zeros((0, 3))
        uvs = np.concatenate(self.FUV) if self.FUV else np.zeros((0, 2))
        me = C.mesh_from_arrays(name, verts, self.F, uvs=uvs,
                                material_indices=[idx[m] for m in self.FM],
                                materials=[mats_all[MAT_NAMES[k]] for k in used], smooth=False)
        if len(me.polygons) != len(self.F):
            raise RuntimeError(f'{name}: polygon count changed in validate ({len(self.F)} -> {len(me.polygons)})')
        me.polygons.foreach_set('use_smooth', np.array(self.FS, bool))
        rgba = np.concatenate([tints, np.ones((len(tints), 1))], 1).astype(np.float32)
        attr = me.color_attributes.new('tint', 'FLOAT_COLOR', 'POINT')
        attr.data.foreach_set('color', rgba.ravel())
        if any(len(f) > 4 for f in self.F):
            # glTF tangents (normal maps) need tris/quads only: ear-clip every n-gon
            import bmesh
            bm = bmesh.new()
            bm.from_mesh(me)
            ng = [f for f in bm.faces if len(f.verts) > 4]
            bmesh.ops.triangulate(bm, faces=ng, quad_method='BEAUTY', ngon_method='EAR_CLIP')
            bm.to_mesh(me)
            bm.free()
        attr = me.color_attributes.get('tint')
        me.color_attributes.active_color = attr
        me.color_attributes.render_color_index = me.color_attributes.find('tint')
        me.update()
        return me


# =============================================================================== wall helpers
class _Frame:
    """Wall frame: W(u, z, d) = O + u*U + z*Z + d*N (d > 0 is outside the wall)."""

    def __init__(self, O, U, N):
        self.O = np.asarray(O, np.float64)
        self.U = np.asarray(U, np.float64)
        self.N = np.asarray(N, np.float64)

    def W(self, u, z, d=0.0):
        return self.O + u * self.U + z * Z + d * self.N

    def pts(self, uz, d=0.0):
        return [self.W(u, z, d) for (u, z) in uz]


def _outline(h, inset=0.0, nseg=8):
    """CCW outline (u, z) of an opening, optionally inset (negative = outset)."""
    u0, u1 = h['u0'] + inset, h['u1'] - inset
    z0, z1 = h['z0'] + (inset if not h.get('floor') else 0.0), h['z1']
    r = h.get('rise', 0.0)
    if r <= 1e-3:
        z1 = z1 - inset
        return [(u0, z0), (u1, z0), (u1, z1), (u0, z1)]
    uc = 0.5 * (u0 + u1)
    hw = 0.5 * (u1 - u0)
    rr = max(r - inset, 0.02)
    pts = [(u0, z0), (u1, z0)]
    for th in np.linspace(0.0, np.pi, nseg + 1):
        pts.append((uc + hw * math.cos(th), z1 + rr * math.sin(th)))
    return pts


def _tunnel(mb, F, outline, d0, d1, matfn, skip_edges=()):
    m = len(outline)
    for k in range(m):
        if k in skip_edges:
            continue
        p = outline[k]
        q = outline[(k + 1) % m]
        du, dz = q[0] - p[0], q[1] - p[1]
        if abs(du) < 1e-9 and abs(dz) < 1e-9:
            continue
        inward = _unit(-dz * F.U + du * Z)
        pts = [F.W(p[0], p[1], d0), F.W(q[0], q[1], d0), F.W(q[0], q[1], d1), F.W(p[0], p[1], d1)]
        mat, tint = matfn(k, 0.5 * (p[1] + q[1]), inward)
        mb.poly(pts, mat, tint, inward)


def _tunnel_out(mb, F, outline, d0, d1, mat, tint):
    """Outer side faces of a raised ring (normals pointing away from the opening)."""
    m = len(outline)
    for k in range(m):
        p = outline[k]
        q = outline[(k + 1) % m]
        du, dz = q[0] - p[0], q[1] - p[1]
        if abs(du) < 1e-9 and abs(dz) < 1e-9:
            continue
        outward = _unit(dz * F.U - du * Z)
        pts = [F.W(p[0], p[1], d0), F.W(q[0], q[1], d0), F.W(q[0], q[1], d1), F.W(p[0], p[1], d1)]
        mb.poly(pts, mat, tint, outward)


def _ring(mb, F, outer, inner, d, mat, tint, skip_edges=()):
    m = len(outer)
    for k in range(m):
        if k in skip_edges:
            continue
        k2 = (k + 1) % m
        pts = [F.W(*outer[k], d), F.W(*outer[k2], d), F.W(*inner[k2], d), F.W(*inner[k], d)]
        mb.poly(pts, mat, tint, F.N)


def _wall_holes(mb, F, ua, ub, zs, ze, holes, bandfn, cuts):
    """Fill the wall rectangle [ua,ub]x[zs,ze] minus the holes' bounding boxes (+arch spandrels).

    Row decomposition: rows are split at hole edges and at `cuts` (band / gradient levels);
    rectangles with the same u-span are merged upward until a cut or a hole edge changes them.
    """
    if ub - ua < 1e-4 or ze - zs < 1e-4:
        return
    cutset = sorted(c for c in cuts if zs + 1e-4 < c < ze - 1e-4)
    zb = {zs, ze, *cutset}
    for h in holes:
        for v in (h['hz0'], h['hz1']):
            if zs + 1e-4 < v < ze - 1e-4:
                zb.add(v)
    zb = sorted(zb)
    rects = []
    open_ = {}
    for za, zc in zip(zb[:-1], zb[1:]):
        if zc - za < 1e-5:
            continue
        zm = 0.5 * (za + zc)
        act = [(h['hu0'], h['hu1']) for h in holes if h['hz0'] < zm < h['hz1']]
        ivs = [(ua, ub)]
        for (o0, o1) in act:
            nxt = []
            for (p, q) in ivs:
                if o1 <= p or o0 >= q:
                    nxt.append((p, q))
                    continue
                if o0 > p:
                    nxt.append((p, o0))
                if o1 < q:
                    nxt.append((o1, q))
            ivs = nxt
        hard = any(abs(za - c) < 1e-5 for c in cutset)
        new_open = {}
        for (p, q) in ivs:
            if q - p < 1e-5:
                continue
            key = (round(p, 5), round(q, 5))
            if key in open_ and not hard:
                new_open[key] = open_.pop(key)
            else:
                new_open[key] = za
        for key, z0 in open_.items():
            rects.append((key[0], key[1], z0, za))
        open_ = new_open
    for key, z0 in open_.items():
        rects.append((key[0], key[1], z0, ze))
    for (c0, c1, z0, z1) in rects:
        mat, tint = bandfn(0.5 * (z0 + z1))
        mb.poly(F.pts([(c0, z0), (c1, z0), (c1, z1), (c0, z1)]), mat, tint, F.N)
    # arch spandrels
    for h in holes:
        r = h.get('rise', 0.0)
        if r <= 1e-3:
            continue
        ol = h['wall_outline']
        arch = ol[2:]
        ztop = h['hz1']
        for p, q in zip(arch[:-1], arch[1:]):
            mat, tint = bandfn(0.5 * (p[1] + ztop))
            mb.poly(F.pts([q, p, (p[0], ztop), (q[0], ztop)]), mat, tint, F.N)


# =============================================================================== roof helpers
def _roof_frame(b):
    """Local roof frame: a along ridge, b across; returns (A, B, a0, a1, b0, b1)."""
    if b['roof']['axis'] == 'x':
        return XA, YA, b['x0'], b['x1'], b['y0'], b['y1']
    # a = y, b = -x  (right handed: Y x -X = Z)
    return YA, -XA, b['y0'], b['y1'], -b['x1'], -b['x0']


def _roof_geom(blk):
    r = blk['roof']
    A, B, a0, a1, b0, b1 = _roof_frame(blk)
    o = r['o']
    tp = math.tan(r['pitch'])
    H = blk['H']
    Ze = H + FASCIA
    B0, B1 = b0 - o, b1 + o
    s = 0.5 * (B1 - B0)
    Bm = 0.5 * (B0 + B1)
    Zr = Ze + s * tp
    outs, rids = [], []
    for k, (aw, sgn) in enumerate(((a0, -1), (a1, 1))):
        e = r['ends'][k]
        if e == 'hip':
            ao = aw + sgn * o
            ar = ao - sgn * s
        elif e == 'gable':
            ao = aw + sgn * r.get('orake', o)
            ar = ao
        else:
            ao = aw + sgn * r.get('ext', (0.0, 0.0))[k]
            ar = ao
        outs.append(ao)
        rids.append(ar)
    if rids[0] > rids[1]:
        m = 0.5 * (rids[0] + rids[1])
        rids = [m, m]
    return dict(A=A, B=B, a0=a0, a1=a1, b0=b0, b1=b1, B0=B0, B1=B1, Bm=Bm, Ze=Ze, Zr=Zr, tp=tp,
                o=o, ao=outs, ar=rids, H=H, ends=r['ends'], s=s)


def _L2W(g, a, b, z):
    return a * g['A'] + b * g['B'] + z * Z


def _roof_z(blk, x, y):
    """Height of the roof surface over world (x, y); -1e9 outside the roof."""
    g = _roof_geom(blk)
    p = np.array([x, y, 0.0])
    a = p @ g['A']
    b = p @ g['B']
    if not (g['B0'] - 1e-6 <= b <= g['B1'] + 1e-6):
        return -1e9
    lo, hi = min(g['ao']), max(g['ao'])
    if not (lo - 1e-6 <= a <= hi + 1e-6):
        return -1e9
    d = min(b - g['B0'], g['B1'] - b)
    if g['ends'][0] == 'hip':
        d = min(d, a - g['ao'][0])
    if g['ends'][1] == 'hip':
        d = min(d, g['ao'][1] - a)
    return g['Ze'] + max(d, 0.0) * g['tp']


# =============================================================================== palettes
# sRGB body colours of real East Bay tract stucco. Under the photo's dusk light the stucco
# reads cool white / light grey with a lavender cast (b/r ~1.3); only two are warm.
STUCCO_COLS = [(0.84, 0.85, 0.86), (0.86, 0.86, 0.87), (0.80, 0.81, 0.83), (0.76, 0.77, 0.80),
               (0.82, 0.82, 0.81), (0.88, 0.87, 0.86), (0.78, 0.78, 0.78), (0.72, 0.74, 0.77),
               (0.85, 0.83, 0.78), (0.80, 0.76, 0.69), (0.83, 0.84, 0.84), (0.74, 0.75, 0.76),
               (0.87, 0.87, 0.88)]
SIDING_COLS = [(0.54, 0.60, 0.58), (0.58, 0.63, 0.67), (0.65, 0.63, 0.57), (0.74, 0.75, 0.74),
               (0.67, 0.60, 0.50), (0.84, 0.81, 0.74), (0.52, 0.58, 0.62), (0.57, 0.57, 0.51),
               (0.62, 0.66, 0.64), (0.76, 0.72, 0.64), (0.82, 0.82, 0.80), (0.68, 0.72, 0.74)]
TRIM_COLS = [(0.90, 0.90, 0.87), (0.88, 0.86, 0.80), (0.86, 0.82, 0.72), (0.92, 0.92, 0.90)]
DARK_TRIM = [(0.36, 0.27, 0.21), (0.30, 0.24, 0.20)]
TILE_TINTS = [(1.0, 1.0, 1.0), (0.95, 0.88, 0.86), (0.80, 0.64, 0.60), (1.0, 0.96, 0.90),
              (0.92, 0.82, 0.76), (0.98, 0.95, 0.95)]
# sRGB composite-shingle blends: weathered wood, charcoal, driftwood, pewter, onyx, sand
SHINGLE_COLS = [(0.45, 0.41, 0.36), (0.33, 0.32, 0.30), (0.50, 0.45, 0.39), (0.41, 0.40, 0.39),
                (0.29, 0.28, 0.27), (0.52, 0.49, 0.44)]
DOOR_COLS = [(0.86, 0.85, 0.82), (0.30, 0.20, 0.14), (0.42, 0.28, 0.18), (0.24, 0.26, 0.30),
             (0.45, 0.18, 0.14), (0.55, 0.42, 0.30)]
# v5 first row (make_house(first_row=<paint seed>), set by placement for street 0's houses): the
# nearest houses get the full spread of real tract paint (beige, tan, greige, light grey, cream, warm
# white, a pinkish tan as on the photo's right), browner/greyer shingle blends, tile blends from buff
# to dark terracotta, and stronger weathering (dirtier bases and eaves, uneven repaint between wings,
# dirt-darkened eaves). The paint has its own random stream: the house's plan (its seed) is unchanged.
FR_STUCCO = [(0.82, 0.78, 0.70), (0.76, 0.69, 0.58), (0.74, 0.72, 0.67), (0.80, 0.80, 0.78),
             (0.86, 0.82, 0.71), (0.84, 0.82, 0.77), (0.80, 0.72, 0.64), (0.70, 0.66, 0.60),
             (0.83, 0.84, 0.84), (0.78, 0.75, 0.68), (0.79, 0.77, 0.73), (0.73, 0.68, 0.62)]
FR_SIDING = [(0.72, 0.69, 0.62), (0.66, 0.64, 0.57), (0.62, 0.64, 0.60), (0.78, 0.76, 0.70),
             (0.60, 0.61, 0.62), (0.70, 0.62, 0.52), (0.80, 0.79, 0.75), (0.56, 0.58, 0.56)]
FR_SHINGLE = [(0.45, 0.41, 0.36), (0.33, 0.32, 0.30), (0.50, 0.46, 0.40), (0.40, 0.34, 0.28),
              (0.43, 0.43, 0.42), (0.26, 0.26, 0.26), (0.46, 0.38, 0.31), (0.55, 0.53, 0.49)]
FR_TILE = [(1.0, 1.0, 1.0), (0.92, 0.84, 0.80), (0.78, 0.62, 0.56), (1.0, 0.95, 0.88),
           (0.86, 0.74, 0.66), (0.95, 0.80, 0.70), (0.70, 0.56, 0.52)]
HERO_BODY = (0.83, 0.84, 0.85)   # the photo's large tile-roofed house: light grey stucco, plain terracotta
# v6: alumawood patio covers in dusk light: their sky-lit tops rendered ~150 (8-bit) at v5's near-white,
# the brightest thing in the first row (walls ~80); weathered off-white / tan read at about wall value
PATIO_COLS = [(0.56, 0.55, 0.53), (0.52, 0.49, 0.43), (0.48, 0.46, 0.42), (0.58, 0.57, 0.55)]
PATIO_TOP = 0.82          # the cover's top faces the open sky: a little darker paint than its edge board
# v6 first-row garage doors (own stream): v5 painted them body-white, so a door and its wall merged into
# one windowless slab (hero x 310-435); real tract doors: white, almond, greige, bronze, wood-tone
FR_GARAGE = [(0.84, 0.83, 0.80), (0.62, 0.58, 0.52), (0.52, 0.50, 0.47), (0.36, 0.31, 0.27),
             (0.46, 0.36, 0.27), (0.70, 0.66, 0.58)]
FR_GARAGE_CONTRAST = 0.15     # least sRGB luminance step between a first-row garage door and its wall
LUM = np.array([0.2126, 0.7152, 0.0722])   # Rec. 709 luminance weights
# v6: the photo's right side shows dark slate composition roofs over the back fence (its eye-level band
# at match rows 760-810 is ~50, v5's light shingle and orange tile roofs there ~88): dark_roof houses
DARK_ROOF = {'shingle': (0.24, 0.24, 0.26), 'tile': (0.62, 0.49, 0.45)}
# v6 hero (the photo's tile-roofed house, its back to the camera; see _hero_blocks): a flatter roof
# (the photo's ridge sits at match row ~787; v5's 23 deg roof on an 11 m block stood ~12 rows higher)
HERO_PITCH = math.atan(3.75 / 12.0)  # 3.75:12 clay tile
HERO_DEPTH = 10.0                    # main block depth (m)
HERO_WING = (4.8, 3.2)               # one-storey hipped wing on its left, toward the camera: width, depth (m)
HERO_PROJ = (5.6, 1.6, 4.9)          # lower two-storey gabled projection: width, depth, plate height (m)
HERO_CHIMNEY = (0.95, 0.8)           # exterior stucco chimney stack between them: width, depth (m)


def _palette(style, rng, fr=None, hero=False):
    sided = style == 'sided_2story'
    med = style.startswith('mediterranean')
    body = STUCCO_COLS[rng.integers(len(STUCCO_COLS))]
    sid = SIDING_COLS[rng.integers(len(SIDING_COLS))]
    if fr is not None:   # first-row paint (own stream: the main draws stay in step)
        body = FR_STUCCO[fr.integers(len(FR_STUCCO))]
        sid = FR_SIDING[fr.integers(len(FR_SIDING))]
        if hero:
            body = HERO_BODY
    if med and rng.random() < 0.25:
        trim = DARK_TRIM[rng.integers(len(DARK_TRIM))]
    elif med:
        trim = tuple(np.clip(np.array(body) * 1.08 + 0.03, 0, 0.93))
    else:
        trim = TRIM_COLS[rng.integers(len(TRIM_COLS))]
    if med or (style == 'ranch_1story' and rng.random() < 0.3):
        roof = 'tile'
        rt = np.array(TILE_TINTS[rng.integers(len(TILE_TINTS))]) * rng.uniform(0.94, 1.0)
        if fr is not None:
            rt = np.array(FR_TILE[0 if hero else fr.integers(len(FR_TILE))]) * fr.uniform(0.90, 1.02)
    else:
        roof = 'shingle'
        sc = np.array(SHINGLE_COLS[rng.integers(len(SHINGLE_COLS))]) * rng.uniform(0.92, 1.06)
        if fr is not None:
            sc = np.array(FR_SHINGLE[fr.integers(len(FR_SHINGLE))]) * fr.uniform(0.88, 1.08)
        rt = sc / TEX_MEAN['shingle']
    frame = (0.90, 0.90, 0.87) if rng.random() < 0.75 else (0.80, 0.74, 0.62)
    door = DOOR_COLS[rng.integers(len(DOOR_COLS))]
    garage = trim if rng.random() < 0.5 and not med else tuple(np.clip(np.array(body) * 1.05, 0, 0.92))
    jit = rng.normal(0, 0.012, 3)
    body = tuple(np.clip(np.array(body) + jit, 0, 1))
    sid = tuple(np.clip(np.array(sid) + jit, 0, 1))
    tints = {
        'stucco': _tint(body, 'stucco'),
        'siding': _tint(sid if sided else body, 'siding'),
        'stucco2': _tint(sid, 'stucco'),
        'trim': _tint(trim, 'trim'),
        'frame': _tint(frame, 'trim'),
        'roof': np.clip(_lin(np.clip(rt, 0, 1)) if roof == 'shingle' else _lin(np.clip(rt, 0, 1)), 0, 1),
        'door': _tint(door, 'door'),
        'garage': _tint(garage, 'garage'),
        'concrete': _tint((0.60, 0.59, 0.56), 'concrete'),
        'found': _tint((0.52, 0.51, 0.49), 'concrete'),
        'glass': _lin((0.17, 0.18, 0.20)),
        'lit': _lin((0.95, 0.80, 0.62)),
        'gutter': _tint(trim, 'trim') * _lin(0.88),
        'metal_dark': _lin((0.22, 0.22, 0.22)),
        'metal_ac': _lin((0.62, 0.61, 0.57)),
        'shadow': _lin((0.20, 0.19, 0.19)),
    }
    return roof, tints


# =============================================================================== planning
def _block(role, x0, x1, y0, y1, H, floors, bands, roof):
    return dict(role=role, x0=float(x0), x1=float(x1), y0=float(y0), y1=float(y1), H=float(H),
                floors=floors, bands=bands, roof=roof, holes={}, segs={})


def _edges(b):
    x0, x1, y0, y1 = b['x0'], b['x1'], b['y0'], b['y1']
    return {
        'front': (np.array([x0, y0, 0.0]), XA.copy(), -YA, x1 - x0),
        'right': (np.array([x1, y0, 0.0]), YA.copy(), XA.copy(), y1 - y0),
        'back': (np.array([x1, y1, 0.0]), -XA, YA.copy(), x1 - x0),
        'left': (np.array([x0, y1, 0.0]), -YA, -XA, y1 - y0),
    }


def _coverage(blocks, i, edge):
    O, U, N, L = _edges(blocks[i])[edge]
    eps = 0.05
    ivs = []
    for j, B in enumerate(blocks):
        if j == i or B.get('virtual'):
            continue
        P0 = O + eps * N
        k = 0 if abs(U[0]) > 0.5 else 1
        jx = 1 - k
        lo = (B['x0'], B['y0'])
        hi = (B['x1'], B['y1'])
        if not (lo[jx] - 1e-6 <= P0[jx] <= hi[jx] + 1e-6):
            continue
        a = (lo[k] - O[k]) * U[k]
        c = (hi[k] - O[k]) * U[k]
        u0, u1 = max(0.0, min(a, c)), min(L, max(a, c))
        if u1 - u0 < 0.05:
            continue
        us = np.linspace(u0, u1, 9)
        rz = max(_roof_z(B, *(O + u * U + eps * N)[:2]) for u in us)
        ivs.append((u0, u1, B['H'], max(rz, B['H'])))
    cuts = sorted(set([0.0, L] + [v for iv in ivs for v in iv[:2]]))
    segs = []
    for a, c in zip(cuts[:-1], cuts[1:]):
        if c - a < 1e-4:
            continue
        m = 0.5 * (a + c)
        zs, zo = SKIRT, 0.0
        for (u0, u1, h, rz) in ivs:
            if u0 - 1e-6 <= m <= u1 + 1e-6:
                zs = max(zs, h)
                zo = max(zo, rz + 0.25)
        if segs and abs(segs[-1][2] - zs) < 1e-6 and abs(segs[-1][3] - zo) < 1e-6:
            segs[-1][1] = c
        else:
            segs.append([a, c, zs, zo])
    return segs


def _wall_ext(blocks, i, k):
    """How far a 'wall' roof end can run into the block it abuts so its ridge meets that block's
    roof (a proper valley), without the extended eaves leaving the neighbour's walls."""
    b = blocks[i]
    g = _roof_geom(b)
    aw = g['a0'] if k == 0 else g['a1']
    sgn = -1 if k == 0 else 1
    p = _L2W(g, aw + sgn * 0.3, g['Bm'], 0.0)
    nbs = [B for j, B in enumerate(blocks) if j != i and B['x0'] - 1e-6 <= p[0] <= B['x1'] + 1e-6
           and B['y0'] - 1e-6 <= p[1] <= B['y1'] + 1e-6]
    if not nbs:
        return 0.0
    nb = max(nbs, key=lambda B: B['H'])
    best = 0.0
    for e in np.arange(0.25, 8.01, 0.25):
        cs = [_L2W(g, aw + sgn * e, bb, 0.0) for bb in (g['B0'], g['B1'])]
        if not all(nb['x0'] - 1e-6 <= c[0] <= nb['x1'] + 1e-6 and nb['y0'] - 1e-6 <= c[1] <= nb['y1'] + 1e-6
                   for c in cs):
            break
        best = float(e)
        if _roof_z(nb, *_L2W(g, aw + sgn * e, g['Bm'], 0.0)[:2]) >= g['Zr'] + 0.05:
            break
    return best


def _floors(blk):
    if blk['floors'] == 1:
        return [(0, 0.0, blk['H'])]
    return [(0, 0.0, FLOOR2), (1, FLOOR2, blk['H'])]


def _hole(kind, u0, u1, z0, z1, **kw):
    h = dict(kind=kind, u0=float(u0), u1=float(u1), z0=float(z0), z1=float(z1), rise=0.0)
    h.update(kw)
    return h


def _free_intervals(a, c, occupied, margin=0.45):
    """Intervals of [a,c] not within `margin` of any occupied (u0,u1)."""
    iv = [(a, c)]
    for (o0, o1) in occupied:
        nxt = []
        for (p, q) in iv:
            lo, hi = o0 - margin, o1 + margin
            if hi <= p or lo >= q:
                nxt.append((p, q))
                continue
            if lo > p:
                nxt.append((p, lo))
            if hi < q:
                nxt.append((hi, q))
        iv = nxt
    return [(p, q) for (p, q) in iv if q - p > 0.05]


def _place_windows(rng, a, c, kind, floor, fz0, zo, H, style, P, occupied=()):
    """Return window holes for one floor along [a, c] on a wall facing `kind`."""
    out = []
    med = style.startswith('mediterranean')
    for (p, q) in _free_intervals(a + 0.25, c - 0.25, occupied, 0.35):
        L = q - p
        if L < 1.3:
            continue
        if kind == 'front':
            k = int(np.clip(round(L / 3.4 + rng.uniform(-0.3, 0.3)), 1, 3))
        elif kind == 'back':
            k = int(np.clip(round(L / 3.8 + rng.uniform(-0.4, 0.3)), 0, 3))
        else:
            k = 1 if rng.random() < (0.55 if L > 3 else 0.3) else 0
            if L > 8 and rng.random() < 0.4:
                k = 2
        if k == 0:
            continue
        slot = L / k
        for i in range(k):
            if kind == 'side':
                choices = [0.6, 0.9, 1.2]
            elif floor == 0 and kind == 'front':
                choices = [1.5, 1.8, 2.1, 2.4]
            else:
                choices = [1.2, 1.5, 1.8]
            w = float(rng.choice(choices))
            w = min(w, slot - 0.7)
            if w < 0.55:
                continue
            uc = p + slot * (i + 0.5) + rng.uniform(-0.1, 0.1) * (slot - w - 0.7)
            head = fz0 + (2.15 if floor == 0 else 2.05)
            if kind == 'side' and w <= 0.6:
                hh = 0.9
            elif floor == 0 and kind == 'front':
                hh = 1.5
            else:
                hh = 1.3 if kind != 'side' else 1.1
            z0 = head - hh
            head = min(head, H - 0.35)
            if z0 < zo:
                continue
            rise = 0.0
            if med and floor == 0 and kind == 'front' and P['arched'] and w >= 1.5:
                rise = min(0.5 * w, H - 0.3 - head, 0.75) if P['floors'] == 2 else min(0.5 * w, H - 0.25 - head)
                rise = max(rise, 0.0) if rise > 0.18 else 0.0
            out.append(_hole('window', uc - w / 2, uc + w / 2, z0, head, rise=rise))
    return out


def _plan(style, seed, first_row=None, hero=False, dark_roof=False):
    if style not in STYLES:
        raise ValueError(f'unknown style {style!r}; expected one of {STYLES}')
    rng = _rng(seed, _sid(style), 7919)
    frr = _rng(int(first_row), _sid(style), 2711) if first_row is not None else None
    hero = bool(hero) and frr is not None
    roofmat, tints = _palette(style, rng, frr, hero)
    if dark_roof:   # v6 (placement: the photo's right, over the bank): dark slate / weathered tile
        dr = np.array(DARK_ROOF[roofmat])
        tints['roof'] = np.clip(_lin(np.clip(dr / TEX_MEAN['shingle'] if roofmat == 'shingle' else dr, 0, 1)), 0, 1)
    if frr is not None and not hero:   # v6 first-row garage doors: own stream (the other draws keep their values)
        k = int(_rng(int(first_row), _sid(style), 4409).integers(len(FR_GARAGE)))
        body_l = float(np.dot(C.linear_to_srgb(tints['stucco'] * _lin(TEX_MEAN['stucco'])), LUM))
        while abs(float(np.dot(FR_GARAGE[k], LUM)) - body_l) < FR_GARAGE_CONTRAST:
            k = (k + 1) % len(FR_GARAGE)       # a door that does not vanish into its wall
        tints['garage'] = _tint(FR_GARAGE[k], 'garage')
    med = style.startswith('mediterranean')
    two = style.endswith('2story')
    # weathering: (base grime, eave grime, roof eave dirt, per-wing repaint spread)
    grime = ((frr.uniform(0.15, 0.27), frr.uniform(0.09, 0.17), frr.uniform(0.06, 0.14), 0.05)
             if frr is not None else (0.13, 0.07, 0.0, 0.0))
    if hero:   # the photo's house reads clean and evenly painted (v6: a little wear between its volumes)
        grime = (0.16, 0.11, 0.0, 0.035)
    P = dict(style=style, seed=seed, roofmat=roofmat, tints=tints, floors=2 if two else 1, grime=grime,
             arched=med and rng.random() < 0.7, grids=rng.random() < (0.6 if med else 0.45),
             casing=style == 'sided_2story' or (style == 'ranch_1story' and rng.random() < 0.5),
             surround=med and rng.random() < 0.55, chimney=None, porch=None, entry=None,
             vents=[], ac=None)
    if style == 'sided_2story':
        pitch = math.radians(rng.uniform(25, 30))
        o = rng.uniform(0.40, 0.55)
    elif style == 'ranch_1story':
        pitch = math.radians(rng.uniform(20, 25))
        o = rng.uniform(0.5, 0.65)
    else:
        pitch = math.radians(rng.uniform(21, 26))
        o = rng.uniform(0.30, 0.42)
    H = H2 if two else H1
    W = rng.uniform(11.5, 14.5) if two else rng.uniform(14.0, 18.0)
    D = rng.uniform(9.5, 11.5) if two else rng.uniform(8.6, 10.5)
    if hero:   # v6: the photo's flatter, shallower tile roof (the draws above stay in the stream)
        pitch, D = HERO_PITCH, HERO_DEPTH

    # wall bands --------------------------------------------------------------
    def bands_for(h, floors, kind=None):
        # a thin exposed concrete strip at floor level; below it (only seen on the downhill side
        # of a sloping lot) a stem wall painted to match the body, as on real hillside houses
        found = [(SKIRT, STEM_TOP, 'stucco', 'stem'), (STEM_TOP, GRADE, 'concrete', 'found')]
        if style == 'sided_2story':
            if floors == 2 and P['mix'] == 'stucco_base':
                return found + [(GRADE, FLOOR2, 'stucco', 'stucco'), (FLOOR2, h, 'siding', 'siding')]
            if floors == 1 and P['mix'] == 'stucco_base':
                return found + [(GRADE, h, 'stucco', 'stucco')]
            return found + [(GRADE, h, 'siding', 'siding')]
        if style == 'ranch_1story' and P['mix'] == 'siding':
            return found + [(GRADE, h, 'siding', 'siding')]
        if style == 'ranch_1story' and P['mix'] == 'mixed' and kind == 'wing':
            return found + [(GRADE, h, 'siding', 'siding')]
        return found + [(GRADE, h, 'stucco', 'stucco')]

    if style == 'sided_2story':
        P['mix'] = 'stucco_base' if rng.random() < 0.55 else 'all'
    elif style == 'ranch_1story':
        P['mix'] = str(rng.choice(['stucco', 'mixed', 'siding'], p=[0.45, 0.35, 0.2]))
    else:
        P['mix'] = 'stucco'
    body_t = tints['stucco2'] if (style == 'sided_2story' and P['mix'] == 'all') else tints['stucco']
    tints['stem'] = np.clip(body_t * 0.80, 0.0, 1.0)
    if frr is not None:   # v5 first row (graded lots): a dirt-darkened stem wall, not a pale band
        tints['stem'] = np.clip(body_t * np.array([0.60, 0.57, 0.52]), 0.0, 1.0)
    gable_style = style == 'sided_2story' and rng.random() < 0.6 or \
        style == 'ranch_1story' and rng.random() < 0.5
    # independent stream for choices added later, so existing seeds keep their layouts
    xr = _rng(seed, _sid(style), 104729)
    med_gable = med and xr.random() < 0.5      # front-facing tile gables, as on the photo's house
    if med:
        # fascia under tile eaves: dark-stained board or body colour in shadow, never a bright outline
        if xr.random() < 0.55:
            fas = np.array(DARK_TRIM[int(xr.integers(len(DARK_TRIM)))])
        else:
            fas = np.clip(np.array(C.linear_to_srgb(body_t * _lin(TEX_MEAN['stucco']))) * 0.72, 0, 1)
        tints['fascia'] = _tint(fas, 'trim')
    else:
        tints['fascia'] = tints['trim']

    def roof(axis, ends, pr=pitch, ov=o):
        return dict(axis=axis, ends=tuple(ends), pitch=pr, o=ov, orake=min(ov, 0.35), mat=roofmat)

    blocks = []
    main_ends = ('gable', 'gable') if gable_style else ('hip', 'hip')
    main = _block('main', -W / 2, W / 2, 0.0, D, H, P['floors'], bands_for(H, P['floors']),
                  roof('x' if W >= D else 'y', main_ends))
    blocks.append(main)
    gside = -1 if rng.random() < 0.5 else 1
    P['gside'] = gside
    # garage ------------------------------------------------------------------
    cars = 3 if (rng.random() < (0.4 if two else 0.3)) else 2
    Wg = 9.4 if cars == 3 else 6.5
    Dg = rng.uniform(6.6, 7.2)
    layout = 'forward' if rng.random() < 0.72 else 'side'
    if layout == 'forward':
        p = rng.uniform(2.4, 4.6)
        gx_out = rng.uniform(0.0, 1.8)
        if gside < 0:
            gx0 = -W / 2 - gx_out
        else:
            gx0 = W / 2 + gx_out - Wg
        gy0, gy1 = -p, -p + Dg
    else:
        p = rng.uniform(0.3, 1.6)
        gx0 = -W / 2 - Wg if gside < 0 else W / 2
        gy0, gy1 = -p, -p + Dg
    if style == 'sided_2story' or (style == 'ranch_1story' and gable_style):
        gr = roof('y', ('gable', 'wall' if layout == 'forward' else 'hip'))
    elif layout == 'forward' and rng.random() < 0.5 and Wg < 7:
        gr = roof('y', ('gable' if med_gable else 'hip', 'wall'))
    else:
        gr = roof('x', ('hip', 'hip') if layout == 'forward' else
                  (('hip', 'wall') if gside > 0 else ('wall', 'hip')))
        if layout == 'side':
            gr = roof('y', ('hip', 'hip')) if Dg > Wg else gr
    garage = _block('garage', gx0, gx0 + Wg, gy0, gy1, H1, 1, bands_for(H1, 1), gr)
    garage['cars'] = cars
    blocks.append(garage)
    # projections / wings ---------------------------------------------------------
    extra = rng.random()
    if two and extra < (0.65 if med else 0.4):
        wp = rng.uniform(3.6, 5.0)
        pp = rng.uniform(0.9, 2.0)
        if gside < 0:
            px1 = W / 2 - rng.uniform(0.0, 1.2)
            px0 = px1 - wp
        else:
            px0 = -W / 2 + rng.uniform(0.0, 1.2)
            px1 = px0 + wp
        pe = ('gable', 'wall') if (gable_style or med_gable) else ('hip', 'wall')
        blocks.append(_block('proj', px0, px1, -pp, 0.0, H, 2, bands_for(H, 2), roof('y', pe)))
    elif extra < 0.85:
        ww = rng.uniform(3.8, 5.2)
        pw = rng.uniform(1.6, 3.2)
        if gside < 0:
            wx1 = W / 2 - rng.uniform(0.0, 0.8)
            wx0 = wx1 - ww
        else:
            wx0 = -W / 2 + rng.uniform(0.0, 0.8)
            wx1 = wx0 + ww
        we = ('gable', 'wall') if (gable_style or med_gable) else ('hip', 'wall')
        blocks.append(_block('wing', wx0, wx1, -pw, 0.1, H1, 1, bands_for(H1, 1, 'wing'),
                             roof('y', we, pr=pitch, ov=min(o, 0.45))))
    # sided houses: bay window ------------------------------------------------------
    if style == 'sided_2story' and rng.random() < 0.55:
        bw = rng.uniform(2.2, 2.8)
        bd = rng.uniform(0.6, 0.85)
        # put it on the main front, opposite the garage, if not already occupied
        bx = (W / 2 - 1.2 - bw) if gside < 0 else (-W / 2 + 1.2)
        cand = (bx, bx + bw)
        clash = any(b['role'] in ('proj', 'wing') and not (cand[1] < b['x0'] - 0.3 or cand[0] > b['x1'] + 0.3)
                    for b in blocks)
        if not clash:
            bay = _block('bay', cand[0], cand[1], -bd, 0.0, 2.55, 1, bands_for(2.55, 1),
                         roof('x', ('hip', 'hip'), pr=math.radians(22), ov=0.18))
            bay['bands'] = [(-0.45, GRADE, 'concrete', 'found')] + bay['bands'][2:]
            blocks.append(bay)
    if hero:
        _hero_blocks(blocks, roof, bands_for, W, D)
        P['grids'] = False      # the photo's windows: plain glass, no muntin grids

    # recentre the footprint ----------------------------------------------------
    xs = [b['x0'] for b in blocks] + [b['x1'] for b in blocks]
    ys = [b['y0'] for b in blocks] + [b['y1'] for b in blocks]
    cx, cy = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys))
    for b in blocks:
        b['x0'] -= cx
        b['x1'] -= cx
        b['y0'] -= cy
        b['y1'] -= cy
    P['footprint'] = (max(xs) - min(xs), max(ys) - min(ys))
    P['blocks'] = blocks
    for bi, b in enumerate(blocks):
        b['roof']['ext'] = tuple(_wall_ext(blocks, bi, k) if b['roof']['ends'][k] == 'wall' else 0.0
                                 for k in (0, 1))

    # openings ------------------------------------------------------------------
    for bi, b in enumerate(blocks):
        for e in ('front', 'right', 'back', 'left'):
            b['segs'][e] = _coverage(blocks, bi, e)
            b['holes'][e] = []
    # garage doors
    O, U, N, L = _edges(garage)['front']
    if cars == 3:
        dws = [4.88, 2.44] if rng.random() < 0.6 else [2.44, 2.44, 2.44]
    else:
        dws = [4.88] if rng.random() < 0.75 else [2.44, 2.44]
    gap = 0.55
    tot = sum(dws) + gap * (len(dws) - 1)
    u = 0.5 * (L - tot)
    for dw in dws:
        garage['holes']['front'].append(_hole('garage', u, u + dw, 0.0, 2.13, floor=True))
        u += dw + gap
    P['garage_span'] = (O[0] + 0.5 * (L - tot), O[0] + 0.5 * (L + tot), garage['y0'])
    # entry on the main front, in the uncovered part nearest the garage
    segs = [s for s in main['segs']['front'] if s[2] <= GRADE + 1e-6 and s[1] - s[0] > 2.2]
    entry_holder, entry_edge = main, 'front'
    if not segs:
        # fall back to the front of a projection / wing
        for b in blocks:
            if b['role'] in ('proj', 'wing'):
                s2 = [s for s in b['segs']['front'] if s[2] <= GRADE + 1e-6 and s[1] - s[0] > 2.2]
                if s2:
                    segs, entry_holder = s2, b
                    break
    if segs:
        gu = (garage['x0'] + garage['x1']) * 0.5 - entry_holder['x0']
        seg = min(segs, key=lambda s: min(abs(s[0] - gu), abs(s[1] - gu)))
        if med:
            ew = float(np.clip(rng.uniform(1.9, 2.5), 0, seg[1] - seg[0] - 0.5))
        else:
            ew = float(np.clip(rng.uniform(1.5, 1.9), 0, seg[1] - seg[0] - 0.5))
        near_left = abs(seg[0] - gu) < abs(seg[1] - gu)
        eu0 = seg[0] + 0.35 if near_left else seg[1] - 0.35 - ew
        if med:
            ez1 = 2.35 if two else 2.2
            rise = min(0.5 * ew, (0.75 if two else H - 0.25 - ez1)) if P['arched'] else 0.0
            depth = rng.uniform(1.0, 1.5)
        else:
            ez1, rise, depth = 2.3, 0.0, 0.25
        ent = _hole('entry', eu0, eu0 + ew, 0.0, ez1, rise=rise, depth=depth, floor=True,
                    sidelight=rng.random() < 0.5)
        entry_holder['holes'][entry_edge].append(ent)
        P['entry'] = (entry_holder, ent)
        if not med:
            ox, oy = entry_holder['x0'], entry_holder['y0']
            pd = rng.uniform(1.4, 1.9)
            px0 = max(ox + eu0 - 0.55, ox + seg[0] + 0.25)
            px1 = min(ox + eu0 + ew + 0.55, ox + seg[1] - 0.25)
            P['porch'] = dict(x0=px0, x1=px1, y0=oy - pd, y1=oy,
                              zt=min(3.15, entry_holder['H'] - 0.05) if two else entry_holder['H'] - 0.02,
                              cols=rng.random() < 0.7)
    # windows
    for bi, b in enumerate(blocks):
        if b['role'] == 'bay':
            Lf = b['x1'] - b['x0']
            b['holes']['front'].append(_hole('window', 0.3, Lf - 0.3, 0.55, 2.1))
            dd = b['y1'] - b['y0']
            if dd >= 0.7:
                for e in ('left', 'right'):
                    b['holes'][e].append(_hole('window', 0.15, dd - 0.15, 0.55, 2.1))
            continue
        for e in ('front', 'right', 'back', 'left'):
            if b['role'] == 'garage' and e == 'front':
                continue
            kind = 'front' if e == 'front' else ('back' if e == 'back' else 'side')
            if b['role'] == 'garage':
                # one man-door or small window on a visible side
                if e in ('left', 'right') and rng.random() < 0.35:
                    for s in b['segs'][e]:
                        if s[2] <= GRADE and s[1] - s[0] > 2.0:
                            uc = 0.5 * (s[0] + s[1])
                            b['holes'][e].append(_hole('door', uc - 0.45, uc + 0.45, 0.0, 2.03, floor=True,
                                                       depth=0.08))
                            break
                continue
            for s in b['segs'][e]:
                occ = [(h['u0'], h['u1']) for h in b['holes'][e]]
                for (f, fz0, fz1) in _floors(b):
                    if s[2] > fz0 + 0.3 and s[3] > fz1 - 0.6:
                        continue
                    zo = max(s[3], fz0 + 0.3) if s[2] > fz0 + 0.3 else fz0 + 0.3
                    occ_f = occ if f == 0 else [(h['u0'], h['u1']) for h in b['holes'][e]
                                                 if h['z1'] + h.get('rise', 0) > fz0 + 0.5]
                    if kind == 'back' and f == 0 and b['role'] == 'main' and s[1] - s[0] > 4 and s[2] <= GRADE:
                        # sliding patio door
                        uc = s[0] + (s[1] - s[0]) * rng.uniform(0.3, 0.7)
                        sl = _hole('window', uc - 1.2, uc + 1.2, 0.05, 2.1, slider=True)
                        b['holes'][e].append(sl)
                        occ_f = occ_f + [(sl['u0'], sl['u1'])]
                    ws = _place_windows(rng, s[0], s[1], kind, f, fz0, zo, b['H'], style, P, occ_f)
                    b['holes'][e].extend(ws)
    # window attributes (consistent per house, a few lit)
    for b in blocks:
        for e, hs in b['holes'].items():
            for h in hs:
                if h['kind'] == 'window':
                    h['lit'] = bool(rng.random() < 0.02)   # dusk: only a few lights are on
                    # what is behind the glass: 0 dark room, 1 curtains, 2 white blinds
                    gv = rng.choice(3, p=[0.5, 0.33, 0.17])
                    h['glass'] = [float(rng.uniform(0.12, 0.17)), float(rng.uniform(0.21, 0.29)),
                                  float(rng.uniform(0.31, 0.39))][gv]
                    h['glass2'] = h['glass'] if rng.random() < 0.7 else float(rng.uniform(0.12, 0.37))
                    h['warm'] = float(rng.uniform(-0.02, 0.04))
                    h['slider'] = h.get('slider', False) or (h['u1'] - h['u0'] > 1.35 and rng.random() < 0.7)
    # tile 'eyebrow' (pent) roof over the ground floor of a 2-story Mediterranean front: the layered
    # tile look of the photo's house. It must clear ground-floor heads/arches and upper-floor sills.
    P['pent'] = None
    if style == 'mediterranean_2story' and xr.random() < 0.55:
        cands = [(sg[0], sg[1]) for sg in main['segs']['front'] if sg[2] <= GRADE + 1e-6 and sg[1] - sg[0] > 3.0]
        if cands:
            a, c = max(cands, key=lambda iv: iv[1] - iv[0])
            a, c = a + 0.45, c - 0.45
            hs = [h for h in main['holes']['front'] if h['u1'] > a and h['u0'] < c]
            low_top = max([h['z1'] + h.get('rise', 0.0) for h in hs if h['z0'] < FLOOR2] + [2.3])
            up_bot = min([h['z0'] - 0.13 for h in hs if h['z0'] >= FLOOR2] + [FLOOR2 + 0.75])
            pp = main['roof']['pitch']
            zt = min(up_bot, FLOOR2 + 0.75)
            for dep in (0.85, 0.7, 0.55):
                if zt - dep * math.tan(pp) - PENT_FASCIA >= low_top + 0.08:
                    P['pent'] = dict(x0=main['x0'] + a, x1=main['x0'] + c, y=main['y0'], zt=zt, dep=dep,
                                     pitch=pp)
                    break
    # chimney ---------------------------------------------------------------------
    if rng.random() < (0.55 if med else 0.4):
        cw, cd = rng.uniform(0.7, 1.0), rng.uniform(1.0, 1.5)
        side = -gside
        cx0 = (main['x1'] - 0.4 - cw - rng.uniform(0, 2.0)) if side > 0 else (main['x0'] + 0.4 + rng.uniform(0, 2.0))
        cy0 = main['y0'] + (main['y1'] - main['y0']) * rng.uniform(0.3, 0.55)
        P['chimney'] = (cx0, cx0 + cw, cy0, cy0 + cd)
    if hero:
        _hero_openings(P)
    # roof vents (near LOD only)
    P['vents'] = [(rng.random(), rng.random(), rng.random()) for _ in range(rng.integers(2, 5))]
    P['ac'] = (-gside, rng.uniform(0.3, 0.7))
    P['solar'] = rng.random() < 0.15 and roofmat == 'shingle'
    P['coach_on'] = rng.random() < 0.35
    P['garage'] = garage
    # v5 first row: aluminium patio cover on the back wall (the arterial-side lots show their backs)
    P['patio'] = None
    if frr is not None and not hero and frr.random() < 0.7:
        W_ = main['x1'] - main['x0']
        pw = min(W_ - 0.8, frr.uniform(4.0, 7.0))
        if pw > 2.5:
            xc = frr.uniform(main['x0'] + 0.4 + pw / 2, main['x1'] - 0.4 - pw / 2)
            col = PATIO_COLS[int(frr.integers(len(PATIO_COLS)))]
            P['patio'] = (xc - pw / 2, xc + pw / 2, frr.uniform(3.0, 3.9), 2.75 if two else 2.5, _tint(col, 'trim'))
    if frr is not None and not hero:
        _first_row_side_windows(P, _rng(int(first_row), _sid(style), 5501))
    if dark_roof:
        P['solar'] = False      # the photo's dark roofs over the bank carry no panels
    return P


def _first_row_side_windows(P, r):
    """v6: the first row is seen from every side (backs over the bank, corner lots turned side-on):
    a main or garage side wall the plan left blank gets a window, a long garage side a man-door and
    a window (own stream ``r``), so it does not read as a windowless slab (hero centre: house 14's
    garage side, 6.8 m of bare stucco)."""
    for b in P['blocks']:
        if b['role'] not in ('main', 'garage'):
            continue
        for e in ('left', 'right'):
            segs = [sg for sg in b['segs'][e] if sg[2] <= GRADE + 1e-6 and sg[1] - sg[0] > 3.0]
            if b['holes'][e] or not segs:
                continue
            a, c = max(segs, key=lambda q: q[1] - q[0])[:2]
            if b['role'] == 'garage' and c - a > 5.5:
                uc = float(r.uniform(a + 0.7, a + 0.35 * (c - a)))
                b['holes'][e].append(_hole('door', uc - 0.45, uc + 0.45, 0.0, 2.03, floor=True, depth=0.08))
                a = uc + 0.45 + 0.6
            w = float(r.choice([0.9, 1.2, 1.5]))
            uc = float(r.uniform(a + 0.6 + w / 2, c - 0.6 - w / 2))
            gv = float(r.uniform(0.12, 0.20))
            b['holes'][e].append(_hole('window', uc - w / 2, uc + w / 2, 1.0, 2.15, rise=0.0, lit=False, glass=gv,
                                       glass2=gv, warm=float(r.uniform(-0.02, 0.04)), slider=w > 1.35))


def _hero_blocks(blocks, roof, bands_for, W, D):
    """v6: the camera-facing side (local +y: the house is turned to show its back) of the photo's
    tile-roofed house: on its left (local +x) a one-storey wing projecting toward the camera under a
    hipped lean-to roof, on its right a lower two-storey projection with a tile gable."""
    ww, wd = HERO_WING
    pw, pd, ph = HERO_PROJ
    blocks.append(_block('wing', W / 2 - ww, W / 2, D - 0.1, D + wd, H1, 1, bands_for(H1, 1, 'wing'),
                         roof('x', ('hip', 'hip'))))
    blocks.append(_block('proj', -W / 2 + 0.5, -W / 2 + 0.5 + pw, D - 0.1, D + pd, ph, 2, bands_for(ph, 2),
                         roof('y', ('wall', 'gable'))))


def _hero_openings(P):
    """v6: few, varied openings on the hero's camera-facing walls (the photo shows one double window
    high on the projection and plain stucco elsewhere; its ground floor is behind the straw), and its
    chimneys: a tall exterior stack between the wing and the projection, a second one on the main
    roof's left."""
    main = P['blocks'][0]
    wing = next(b for b in P['blocks'] if b['role'] == 'wing' and b['y1'] > main['y1'])
    proj = next(b for b in P['blocks'] if b['role'] == 'proj' and b['y1'] > main['y1'])
    main['holes']['back'] = []
    wl = wing['x1'] - wing['x0']
    wing['holes']['back'] = [_hole('window', 0.45 * wl - 0.8, 0.45 * wl + 0.8, 0.9, 2.15, rise=0.0, slider=True)]
    pl = proj['x1'] - proj['x0']
    uc = 0.55 * pl
    proj['holes']['back'] = [_hole('window', uc - 0.95, uc + 0.95, proj['H'] - 1.75, proj['H'] - 0.5, rise=0.0,
                                   slider=True)]
    for e in ('left', 'right'):
        proj['holes'][e] = []
    cw, cd = HERO_CHIMNEY
    cx1 = wing['x0'] - 0.08
    P['chimney_ext'] = (cx1 - cw, cx1, main['y1'] - 0.05, main['y1'] + cd)
    rx = main['x1'] - 2.6
    ry = main['y0'] + 0.30 * (main['y1'] - main['y0'])
    P['chimney'] = (rx, rx + 0.85, ry, ry + 1.1)


def _emit_coach_lights(mb, P):
    g = P['garage']
    T = P['tints']
    hs = [h for h in g['holes']['front'] if h['kind'] == 'garage']
    if not hs:
        return
    u_left = min(h['u0'] for h in hs) - 0.32
    u_right = max(h['u1'] for h in hs) + 0.32
    F = _Frame((g['x0'], g['y0'], 0.0), XA, -YA)
    body = 'lit' if P['coach_on'] else 'glass'
    bt = T['lit'] if P['coach_on'] else _lin((0.30, 0.28, 0.24))
    for u in (u_left, u_right):
        if u < 0.1 or u > g['x1'] - g['x0'] - 0.1:
            continue
        z = 1.95
        _sill(mb, F, u - 0.06, u + 0.06, z - 0.14, z + 0.14, 0.0, 0.03, 'metal', T['metal_dark'])
        c = F.W(u, z, 0.13)
        mb.obox(c, XA, -YA, Z, 0.085, 0.085, 0.15, body, bt, skip=('-z', '+z'))
        mb.obox(c + Z * 0.17, XA, -YA, Z, 0.11, 0.11, 0.025, 'metal', T['metal_dark'])
        mb.obox(c - Z * 0.165, XA, -YA, Z, 0.095, 0.095, 0.018, 'metal', T['metal_dark'])
        mb.obox(F.W(u, z + 0.05, 0.065), XA, -YA, Z, 0.02, 0.05, 0.02, 'metal', T['metal_dark'])


# =============================================================================== house assembly
def _band_fn(b, T, H, zs_top=None, gr=(0.13, 0.07)):
    bands = b['bands']

    def grime(P):
        z = P[:, 2]
        g = 1.0 - gr[0] * (1.0 - _ss(GRADE, 0.95, z)) * (z > GRADE - 0.01)
        g *= 1.0 - gr[1] * _ss(H - 0.8, H, z)
        return g[:, None]

    def fn(zm):
        for (z0, z1, mat, tk) in bands:
            if z0 - 1e-6 <= zm <= z1 + 1e-6:
                base = T[tk]
                if mat == 'concrete':
                    return mat, base
                return mat, (lambda P, base=base: base[None, :] * grime(P))
        z0, z1, mat, tk = bands[-1]
        return mat, T[tk]
    return fn


def _emit_window(mb, F, h, P, T, lod, bandfn, casing, surround):
    """Window insert for one hole (the wall hole itself is cut by the caller)."""
    glass_mat = 'lit' if h.get('lit') else 'glass'
    gv = h.get('glass', 0.14)
    gv2 = h.get('glass2', gv)
    wm = h.get('warm', 0.0)
    gcol = lambda v: _lin(np.clip(np.array([v + wm, v + 0.3 * wm, v - 0.5 * wm + 0.012]), 0, 1))
    gt = T['lit'] if h.get('lit') else gcol(gv)
    gt2 = T['lit'] if h.get('lit') else gcol(gv2)
    fr = T['frame']
    nseg = 8 if lod == 'near' else 4
    if lod == 'far':
        # no frame geometry: fold the frame/casing area into the glass colour to avoid a LOD pop
        k = 0.36 if casing else 0.2
        fc = T['trim'] if casing else fr
        ft = gt if h.get('lit') else (1 - k) * gcol(0.5 * (gv + gv2)) + k * np.asarray(fc) * 0.85
        mb.poly(F.pts(_outline(h, 0.0, nseg)), glass_mat, ft, F.N)
        return
    if lod == 'mid':
        out = _outline(h, -0.10 if casing else 0.0, nseg)
        inn = _outline(h, 0.06, nseg)
        _ring(mb, F, out, inn, 0.0, 'trim', T['trim'] if casing else fr)
        if h['rise'] > 1e-3 or h.get('slider') or gv2 == gv:
            mb.poly(F.pts(inn), glass_mat, gt, F.N)
        else:
            zm = 0.5 * (h['z0'] + h['z1'])
            a, b2, c, e = h['u0'] + 0.06, h['u1'] - 0.06, h['z0'] + 0.06, h['z1'] - 0.06
            mb.poly(F.pts([(a, c), (b2, c), (b2, zm), (a, zm)]), glass_mat, gt, F.N)
            mb.poly(F.pts([(a, zm), (b2, zm), (b2, e), (a, e)]), glass_mat, gt2, F.N)
        return
    # near -----------------------------------------------------------------------
    d = 0.10
    fw = 0.055
    gd = 0.035
    o0 = _outline(h, 0.0, nseg)
    wall_mat, wall_t = bandfn(0.5 * (h['z0'] + h['z1']))
    pc = 0.0
    if casing:
        cw, pc = 0.095, 0.022
        oc = _outline(h, -cw, nseg)
        _ring(mb, F, oc, o0, pc, 'trim', T['trim'], skip_edges=(0,))
        _tunnel_out(mb, F, oc, 0.0, pc, 'trim', T['trim'])
        # sill nose
        u0, u1, z0 = h['u0'] - cw - 0.03, h['u1'] + cw + 0.03, h['z0']
        _sill(mb, F, u0, u1, z0 - 0.055, z0, 0.0, pc + 0.035, 'trim', T['trim'])
        _sill(mb, F, h['u0'] - cw, h['u1'] + cw, z0 - cw - 0.02, z0 - 0.055, 0.0, pc, 'trim', T['trim'])
    elif surround:
        cw, pc = 0.11, 0.03
        oc = _outline(h, -cw, nseg)
        st = wall_t
        _ring(mb, F, oc, o0, pc, wall_mat, st, skip_edges=(0,))
        _tunnel_out(mb, F, oc, 0.0, pc, wall_mat, st)
        _sill(mb, F, h['u0'] - cw - 0.04, h['u1'] + cw + 0.04, h['z0'] - 0.09, h['z0'], 0.0, pc + 0.03,
              wall_mat, st)
    else:
        _sill(mb, F, h['u0'] - 0.05, h['u1'] + 0.05, h['z0'] - 0.06, h['z0'], 0.0, 0.045, wall_mat, wall_t)
    # reveal (jambs), frame, glass
    rev_mat = 'trim' if (casing or wall_mat == 'siding') else wall_mat
    rev_t = T['trim'] if rev_mat == 'trim' else wall_t
    _tunnel(mb, F, o0, pc, -d, lambda k, zm, nn: (rev_mat, rev_t))
    inn = _outline(h, fw, nseg)
    _ring(mb, F, o0, inn, -d, 'trim', fr)
    _tunnel(mb, F, inn, -d, -d - gd, lambda k, zm, nn: ('trim', fr))
    if h['rise'] > 1e-3 or h.get('slider') or gv2 == gv:
        mb.poly(F.pts(inn, -d - gd), glass_mat, gt, F.N)
    else:
        a, b2, c = h['u0'] + fw, h['u1'] - fw, h['z0'] + fw
        e = h['z1'] - fw
        zm = c + 0.5 * (e - c)
        mb.poly(F.pts([(a, c), (b2, c), (b2, zm), (a, zm)], -d - gd), glass_mat, gt, F.N)
        mb.poly(F.pts([(a, zm), (b2, zm), (b2, e), (a, e)], -d - gd), glass_mat, gt2, F.N)
    # meeting rail and grids
    iu0, iu1, iz0, iz1 = h['u0'] + fw, h['u1'] - fw, h['z0'] + fw, h['z1'] - (fw if h['rise'] <= 1e-3 else 0.0)
    dr = -d - gd + 0.022
    if h.get('slider'):
        um = 0.5 * (iu0 + iu1)
        _bar(mb, F, um - 0.028, um + 0.028, iz0, iz1, dr, -d - gd, 'trim', fr)
        sashes = [(iu0, um - 0.028, iz0, iz1), (um + 0.028, iu1, iz0, iz1)]
    else:
        zm = iz0 + 0.5 * (iz1 - iz0)
        _bar(mb, F, iu0, iu1, zm - 0.028, zm + 0.028, dr, -d - gd, 'trim', fr)
        sashes = [(iu0, iu1, iz0, zm - 0.028), (iu0, iu1, zm + 0.028, iz1)]
    if P['grids'] and h['rise'] <= 1e-3:
        for (a, b2, c, e) in sashes:
            nu = max(1, int(round((b2 - a) / 0.32)))
            nz = max(1, int(round((e - c) / 0.36)))
            for i in range(1, nu):
                u = a + (b2 - a) * i / nu
                mb.poly(F.pts([(u - 0.011, c), (u + 0.011, c), (u + 0.011, e), (u - 0.011, e)], -d - gd + 0.008),
                        'trim', fr, F.N)
            for j in range(1, nz):
                z = c + (e - c) * j / nz
                mb.poly(F.pts([(a, z - 0.011), (b2, z - 0.011), (b2, z + 0.011), (a, z + 0.011)], -d - gd + 0.009),
                        'trim', fr, F.N)


def _bar(mb, F, u0, u1, z0, z1, dfront, dback, mat, tint):
    mb.poly(F.pts([(u0, z0), (u1, z0), (u1, z1), (u0, z1)], dfront), mat, tint, F.N)
    for (p, q, nn) in (((u0, z0), (u1, z0), -Z), ((u1, z1), (u0, z1), Z),
                       ((u0, z1), (u0, z0), -F.U), ((u1, z0), (u1, z1), F.U)):
        mb.poly([F.W(*p, dback), F.W(*q, dback), F.W(*q, dfront), F.W(*p, dfront)], mat, tint, nn)


def _sill(mb, F, u0, u1, z0, z1, d0, d1, mat, tint):
    """Box on the wall face from depth d0 to d1 (no back face)."""
    c = lambda u, z, d: F.W(u, z, d)
    mb.poly([c(u0, z0, d1), c(u1, z0, d1), c(u1, z1, d1), c(u0, z1, d1)], mat, tint, F.N)
    mb.poly([c(u0, z1, d0), c(u0, z1, d1), c(u1, z1, d1), c(u1, z1, d0)], mat, tint, Z)
    mb.poly([c(u0, z0, d0), c(u1, z0, d0), c(u1, z0, d1), c(u0, z0, d1)], mat, tint, -Z)
    mb.poly([c(u0, z0, d0), c(u0, z0, d1), c(u0, z1, d1), c(u0, z1, d0)], mat, tint, -F.U)
    mb.poly([c(u1, z0, d0), c(u1, z1, d0), c(u1, z1, d1), c(u1, z0, d1)], mat, tint, F.U)


def _emit_garage(mb, F, h, T, lod, bandfn, casing):
    o0 = _outline(h)
    u0, u1, z0, z1 = h['u0'], h['u1'], h['z0'], h['z1']
    uv = lambda pts: np.array([((u - u0) / 2.44, (z - z0) / (z1 - z0)) for (u, z) in pts])
    if lod == 'far':
        pts = [(u0, z0), (u1, z0), (u1, z1), (u0, z1)]
        mb.poly(F.pts(pts), 'garage', T['garage'], F.N, uv=uv(pts))
        return
    d = 0.14
    wall_mat, wall_t = bandfn(1.5)
    if casing and lod == 'near':
        cw, pc = 0.12, 0.022
        oc = _outline(h, -cw)
        _ring(mb, F, oc, o0, pc, 'trim', T['trim'], skip_edges=(0,))
        _tunnel_out(mb, F, oc, 0.0, pc, 'trim', T['trim'])
        rev = ('trim', T['trim'])
    else:
        pc = 0.0
        rev = (wall_mat, wall_t) if wall_mat != 'siding' else ('trim', T['trim'])
    _tunnel(mb, F, o0, pc, -d, lambda k, zm, nn: rev, skip_edges=(0,))
    pts = [(u0, z0), (u1, z0), (u1, z1), (u0, z1)]
    mb.poly(F.pts(pts, -d), 'garage', T['garage'], F.N, uv=uv(pts))
    if lod == 'near':
        # weather-strip stop moulding
        for (a, b2, c, e) in ((u0, u0 + 0.05, z0, z1), (u1 - 0.05, u1, z0, z1), (u0, u1, z1 - 0.05, z1)):
            _bar(mb, F, a, b2, c, e, -d + 0.03, -d, 'trim', T['trim'] * 0.8)


def _emit_door(mb, F, u0, u1, z0, z1, d, T, lod, frame_t):
    """A hinged door set into the plane at depth d (hole already cut)."""
    pts = [(u0, z0), (u1, z0), (u1, z1), (u0, z1)]
    uv = np.array([((u - u0) / (u1 - u0), (z - z0) / (z1 - z0)) for (u, z) in pts])
    if lod != 'near':
        mb.poly(F.pts(pts, d), 'door', T['door'], F.N, uv=uv)
        return
    rec = 0.06
    _tunnel(mb, F, pts, d, d - rec, lambda k, zm, nn: ('trim', frame_t), skip_edges=(0,))
    mb.poly(F.pts(pts, d - rec), 'door', T['door'], F.N, uv=uv)
    oc = [(u0 - 0.08, z0), (u1 + 0.08, z0), (u1 + 0.08, z1 + 0.08), (u0 - 0.08, z1 + 0.08)]
    _ring(mb, F, oc, pts, d + 0.02, 'trim', frame_t, skip_edges=(0,))
    _tunnel_out(mb, F, oc, d, d + 0.02, 'trim', frame_t)


def _emit_entry(mb, F, h, P, T, lod, bandfn):
    o0 = _outline(h, 0.0, 8 if lod == 'near' else 4)
    dep = h.get('depth', 0.3)
    wall_mat, wall_t = bandfn(1.5)
    if lod == 'far':
        mb.poly(F.pts(o0), wall_mat, (lambda P_, wt=wall_t: (wt(P_) if callable(wt) else wt) * 0.3), F.N)
        return
    rev_t = wall_t
    rev_mat = wall_mat if wall_mat != 'siding' else 'trim'
    if rev_mat == 'trim':
        rev_t = T['trim']

    def mf(k, zm, nn):
        if k == 0:
            return 'concrete', T['concrete']
        return rev_mat, rev_t
    _tunnel(mb, F, o0, 0.0, -dep, mf)
    # back wall of the porch with the door (and a sidelight)
    u0, u1 = h['u0'], h['u1']
    w = u1 - u0
    dw = 0.91 if w < 2.1 else 1.07
    dh = 2.03 if h['z1'] < 2.3 else 2.24
    sl = h.get('sidelight') and w - dw > 0.75
    if sl:
        du0 = u0 + 0.5 * (w - dw - 0.42) + 0.42
    else:
        du0 = u0 + 0.5 * (w - dw)
    holes = [dict(hu0=du0, hu1=du0 + dw, hz0=0.0, hz1=dh)]
    if sl:
        holes.append(dict(hu0=du0 - 0.42, hu1=du0 - 0.06, hz0=0.0, hz1=dh))
    Fb = _Frame(F.O - dep * F.N, F.U, F.N)
    _wall_holes(mb, Fb, u0, u1, 0.0, h['z1'], holes,
                lambda zm: (rev_mat, rev_t) if rev_mat != 'concrete' else (wall_mat, wall_t), [])
    if h.get('rise', 0) > 1e-3:
        arch = o0[2:]
        mb.poly(Fb.pts([(u1, h['z1'])] + arch[1:-1] + [(u0, h['z1'])]), rev_mat, rev_t, F.N)
    _emit_door(mb, Fb, du0, du0 + dw, 0.0, dh, 0.0, T, lod, T['trim'])
    if sl:
        sp = [(du0 - 0.42, 0.0), (du0 - 0.06, 0.0), (du0 - 0.06, dh), (du0 - 0.42, dh)]
        if lod == 'near':
            _tunnel(mb, Fb, sp, 0.0, -0.06, lambda k, zm, nn: ('trim', T['frame']), skip_edges=(0,))
        mb.poly(Fb.pts(sp, -0.06 if lod == 'near' else 0.0), 'glass', T['glass'], F.N)
    # porch ceiling light glow? no: keep it dark. Stoop slab
    if lod == 'near':
        mb.poly([F.W(u0, 0.0, -0.001), F.W(u1, 0.0, -0.001), F.W(u1, 0.0, -dep), F.W(u0, 0.0, -dep)],
                'concrete', T['concrete'], Z)


def _block_f(P, b):
    """Small per-block brightness factor for wall materials (repaint / weathering differences)."""
    sp = P['grime'][3]
    return _rng(P['seed'], 4242, int(b['x0'] * 100) & 0xFFFF).uniform(0.97 - sp, 1.02 + 0.3 * sp)


def _emit_walls(mb, P, b, lod):
    T = dict(P['tints'])
    f = _block_f(P, b)
    for k in ('stucco', 'siding', 'stucco2'):
        T[k] = np.clip(T[k] * f, 0, 1)
    H = b['H']
    bfn = _band_fn(b, T, H, gr=P['grime'][:2])
    casing = P['casing']
    surround = P['surround']
    cuts = [z for (z0, z1, m, t) in b['bands'] for z in (z0, z1)]
    if lod == 'near':
        cuts += [0.95, H - 0.8]
    for e, (O, U, N, L) in _edges(b).items():
        F = _Frame(O, U, N)
        holes = b['holes'][e]
        for s in b['segs'][e]:
            a, c, zs, zo = s
            if zs >= H - 1e-6:
                continue
            hs = [h for h in holes if h['u0'] >= a - 1e-6 and h['u1'] <= c + 1e-6]
            wh = []
            for h in hs:
                ol = _outline(h, 0.0, 8 if lod == 'near' else 4)
                outset = 0.10 if (lod == 'mid' and casing and h['kind'] == 'window') else 0.0
                if outset:
                    ol = _outline(h, -outset, 4)
                hh = dict(hu0=h['u0'] - outset, hu1=h['u1'] + outset, hz0=max(h['z0'] - outset, zs),
                          hz1=h['z1'] + (h['rise'] if h['rise'] > 1e-3 else 0.0) + outset,
                          rise=h['rise'], wall_outline=ol)
                if h['rise'] > 1e-3:
                    hh['hz1'] = h['z1'] + h['rise'] + outset
                wh.append(hh)
            _wall_holes(mb, F, a, c, zs, H, wh, bfn, cuts)
            for h in hs:
                if h['kind'] == 'window':
                    _emit_window(mb, F, h, P, T, lod, bfn, casing, surround)
                elif h['kind'] == 'garage':
                    _emit_garage(mb, F, h, T, lod, bfn, casing)
                elif h['kind'] == 'entry':
                    _emit_entry(mb, F, h, P, T, lod, bfn)
                elif h['kind'] == 'door':
                    _emit_door(mb, F, h['u0'], h['u1'], h['z0'], h['z1'], 0.0, T, lod, T['trim'])
            # trim details on siding walls
            if lod == 'near':
                _wall_trim(mb, F, b, s, e, L, T, P)


def _emit_walls_xfar(mb, P, b):
    """Hillside LOD: uncut wall planes (split only at material bands) with the windows, garage and
    entry as flat quads 3 cm proud of the wall. About a quarter of the far LOD's triangles."""
    T = dict(P['tints'])
    f = _block_f(P, b)
    for k in ('stucco', 'siding', 'stucco2'):
        T[k] = np.clip(T[k] * f, 0, 1)
    H = b['H']
    bfn = _band_fn(b, T, H, gr=P['grime'][:2])
    cuts = [z for (z0, z1, m, t) in b['bands'] for z in (z0, z1)]
    casing = P['casing']
    for e, (O, U, N, L) in _edges(b).items():
        F = _Frame(O, U, N)
        for s in b['segs'][e]:
            a, c, zs, zo = s
            if zs >= H - 1e-6:
                continue
            _wall_holes(mb, F, a, c, zs, H, [], bfn, cuts)
            for h in b['holes'][e]:
                if h['u0'] < a - 1e-6 or h['u1'] > c + 1e-6:
                    continue
                z1 = h['z1'] + (h['rise'] if h.get('rise', 0.0) > 1e-3 else 0.0)
                rect = [(h['u0'], max(h['z0'], zs)), (h['u1'], max(h['z0'], zs)), (h['u1'], z1), (h['u0'], z1)]
                if h['kind'] == 'window':
                    gv = 0.5 * (h.get('glass', 0.14) + h.get('glass2', h.get('glass', 0.14)))
                    wm = h.get('warm', 0.0)
                    g = _lin(np.clip(np.array([gv + wm, gv + 0.3 * wm, gv - 0.5 * wm + 0.012]), 0, 1))
                    k = 0.36 if casing else 0.2
                    fc = T['trim'] if casing else T['frame']
                    col = T['lit'] if h.get('lit') else (1 - k) * g + k * np.asarray(fc) * 0.85
                    mb.poly(F.pts(rect, 0.03), 'lit' if h.get('lit') else 'glass', col, F.N)
                elif h['kind'] == 'garage':
                    mb.poly(F.pts(rect, 0.03), 'garage', T['garage'], F.N,
                            uv=np.array([((u - h['u0']) / 2.44, (z - rect[0][1]) / max(z1 - rect[0][1], 1e-3))
                                         for (u, z) in rect]))
                else:   # recessed entry / door: reads as a dark opening from afar
                    wall_mat, wall_t = bfn(1.5)
                    mb.poly(F.pts(rect, 0.03), wall_mat,
                            (lambda P_, wt=wall_t: (wt(P_) if callable(wt) else wt) * 0.3), F.N)


def _wall_trim(mb, F, b, s, e, L, T, P):
    a, c, zs, zo = s
    sided = [(z0, z1) for (z0, z1, m, t) in b['bands'] if m == 'siding']
    for (z0, z1) in sided:
        za = max(z0, zs)
        if z1 - za < 0.2:
            continue
        # corner boards at true outside corners
        for at_start in (True, False):
            u = a if at_start else c
            if (at_start and a > 1e-3) or (not at_start and c < L - 1e-3):
                continue
            if at_start:
                _sill(mb, F, -0.024, 0.09, za, z1, 0.0, 0.024, 'trim', T['trim'])
            else:
                _sill(mb, F, L - 0.09, L + 0.024, za, z1, 0.0, 0.024, 'trim', T['trim'])
    # belly band between a stucco base and siding
    above = [bd for bd in b['bands'] if bd[0] >= GRADE - 1e-6]
    if len(above) >= 2 and above[0][2] != above[1][2]:
        zb = above[0][1]
        if zs < zb:
            ua = a - (0.03 if a < 1e-3 else 0.0)
            ub = c + (0.03 if c > L - 1e-3 else 0.0)
            _sill(mb, F, ua, ub, zb - 0.09, zb + 0.09, 0.0, 0.035, 'trim', T['trim'])


def _emit_gables(mb, P, b, lod):
    """Gable-end triangles and attic vents."""
    g = _roof_geom(b)
    T = P['tints']
    top_band = b['bands'][-1]
    mat = top_band[2]
    tint = T[top_band[3]]
    if P['style'] == 'ranch_1story' and P['mix'] == 'mixed':
        mat, tint = 'siding', T['siding']
    if P['style'] == 'sided_2story':
        mat, tint = 'siding', T['siding']        # gables of sided houses are always sided
    if mat == 'concrete':
        mat, tint = 'stucco', T['stucco']
    # match the wall top below: per-block factor and the under-eave darkening of _band_fn
    tint = np.clip(np.asarray(tint) * _block_f(P, b) * 0.93, 0, 1)
    H = b['H']
    for k in (0, 1):
        if g['ends'][k] == 'wall':
            # close the roof volume where it runs into the neighbouring block
            ao = g['ao'][k]
            sgn = -1 if k == 0 else 1
            Ze = g['Ze']
            pts = [(g['B0'], Ze - FASCIA), (g['B1'], Ze - FASCIA), (g['B1'], Ze), (g['Bm'], g['Zr']), (g['B0'], Ze)]
            mb.poly([_L2W(g, ao, bb, z) for (bb, z) in pts], mat, tint, sgn * g['A'])
            continue
        if g['ends'][k] != 'gable':
            continue
        aw = g['a0'] if k == 0 else g['a1']
        sgn = -1 if k == 0 else 1
        n = sgn * g['A']
        # is this gable wall exposed? check coverage of the matching edge near the top
        ename = _edge_for_normal(n)
        segs = b['segs'][ename]
        if segs and all(s[2] >= H - 1e-6 for s in segs):
            continue
        zt = H + g['o'] * g['tp']
        pts = [(g['b0'], H), (g['b1'], H), (g['b1'], zt), (g['Bm'], g['Zr'] - FASCIA), (g['b0'], zt)]
        W = [_L2W(g, aw, bb, z) for (bb, z) in pts]
        mb.poly(W, mat, tint, n)
        if lod == 'near':
            # louvred attic vent near the peak
            Fv = _Frame(_L2W(g, aw, 0.0, 0.0), _unit(np.cross(Z, n)), n)
            ub = (_L2W(g, aw, g['Bm'], 0.0) - Fv.O) @ Fv.U
            zc = 0.5 * (H + g['Zr'] - FASCIA) + 0.25
            vw, vh = 0.55, 0.42
            _sill(mb, Fv, ub - vw / 2 - 0.07, ub + vw / 2 + 0.07, zc - vh / 2 - 0.07, zc + vh / 2 + 0.07,
                  0.0, 0.02, 'trim', T['trim'])
            mb.poly(Fv.pts([(ub - vw / 2, zc - vh / 2), (ub + vw / 2, zc - vh / 2), (ub + vw / 2, zc + vh / 2),
                            (ub - vw / 2, zc + vh / 2)], 0.021), 'metal', T['shadow'], n)


def _edge_for_normal(n):
    if n[1] < -0.5:
        return 'front'
    if n[1] > 0.5:
        return 'back'
    if n[0] > 0.5:
        return 'right'
    return 'left'


def _emit_roof(mb, P, b, lod, store_planes):
    g = _roof_geom(b)
    T = P['tints']
    rm = b['roof']['mat']
    rt = T['roof']
    trim_t = T['trim']
    fas_t = T.get('fascia', trim_t) if rm == 'tile' else trim_t
    Ze, Zr, tp = g['Ze'], g['Zr'], g['tp']
    B0, B1, Bm = g['B0'], g['B1'], g['Bm']
    ao0, ao1 = g['ao']
    ar0, ar1 = g['ar']
    H = g['H']
    w = lambda a, bb, z: _L2W(g, a, bb, z)
    sp, cp = math.sin(b['roof']['pitch']), math.cos(b['roof']['pitch'])
    A, Bv = g['A'], g['B']
    planes = []
    # main slopes
    p0 = [w(ao0, B0, Ze), w(ao1, B0, Ze), w(ar1, Bm, Zr), w(ar0, Bm, Zr)]
    n0 = -sp * Bv + cp * Z
    p1 = [w(ao1, B1, Ze), w(ao0, B1, Ze), w(ar0, Bm, Zr), w(ar1, Bm, Zr)]
    n1 = sp * Bv + cp * Z
    planes += [(p0, n0), (p1, n1)]
    if g['ends'][0] == 'hip':
        planes.append(([w(ao0, B1, Ze), w(ao0, B0, Ze), w(ar0, Bm, Zr)], -sp * A + cp * Z))
    if g['ends'][1] == 'hip':
        planes.append(([w(ao1, B0, Ze), w(ao1, B1, Ze), w(ar1, Bm, Zr)], sp * A + cp * Z))
    pr = _rng(P['seed'], int(b['x0'] * 100) & 0xFFFF, int(b['y0'] * 100) & 0xFFFF)
    for pi_, (pts, nn) in enumerate(planes):
        rt_p = np.clip(np.asarray(rt) * pr.uniform(0.95, 1.04) * (1 + pr.normal(0, 0.015, 3)), 0, 1)
        kd = P['grime'][2] if rm == 'shingle' else 0.0
        if kd > 0:   # v5 first row: dirt-darkened lower courses (runoff), clean toward the ridge
            rt_p = (lambda Q, c=rt_p, k=kd, z0=Ze, z1=Ze + 0.6 * (Zr - Ze):
                    c[None, :] * (1.0 - k * (1.0 - _ss(z0, z1, Q[:, 2])))[:, None])
        mb.poly(pts, rm, rt_p, nn, origin=pts[0])
        store_planes.append((pts, nn, rm))
        if rm == 'tile' and lod == 'near':
            if pi_ < 2:
                e0 = g['ends'][0] if pi_ == 0 else g['ends'][1]
                e1 = g['ends'][1] if pi_ == 0 else g['ends'][0]
                ins = (0.3 * cp if e0 == 'hip' else 0.0, 0.3 * cp if e1 == 'hip' else 0.0)
            else:
                ins = (0.3 * cp, 0.3 * cp)
            _eave_course(mb, pts, nn, rt, ins)
    if lod == 'xfar':   # 1.3 km+: the eave boards are sub-pixel
        return
    # fascia + soffit along eaves (sides)
    for (Bx, sgn, bw) in ((B0, -1, g['b0']), (B1, 1, g['b1'])):
        nn = sgn * Bv
        mb.poly([w(ao0, Bx, Ze - FASCIA), w(ao1, Bx, Ze - FASCIA), w(ao1, Bx, Ze), w(ao0, Bx, Ze)],
                'trim', fas_t, nn)
        # soffit: to the wall line (mitred at hip ends, to the gable wall plane at gable ends)
        aw0 = g['a0'] if g['ends'][0] != 'wall' else ao0
        aw1 = g['a1'] if g['ends'][1] != 'wall' else ao1
        mb.poly([w(ao0 if g['ends'][0] == 'hip' else aw0, Bx, H),
                 w(ao1 if g['ends'][1] == 'hip' else aw1, Bx, H),
                 w(aw1, bw, H), w(aw0, bw, H)], 'trim', trim_t, -Z)
    for k in (0, 1):
        e = g['ends'][k]
        ao = g['ao'][k]
        aw = g['a0'] if k == 0 else g['a1']
        sgn = -1 if k == 0 else 1
        if e == 'hip':
            mb.poly([w(ao, B0, Ze - FASCIA), w(ao, B1, Ze - FASCIA), w(ao, B1, Ze), w(ao, B0, Ze)],
                    'trim', fas_t, sgn * A)
            mb.poly([w(ao, B0, H), w(ao, B1, H), w(aw, g['b1'], H), w(aw, g['b0'], H)], 'trim', trim_t, -Z)
        elif e == 'gable':
            for (Bx, sb) in ((B0, -1), (B1, 1)):
                # rake board
                mb.poly([w(ao, Bx, Ze - FASCIA), w(ao, Bm, Zr - FASCIA), w(ao, Bm, Zr), w(ao, Bx, Ze)],
                        'trim', fas_t, sgn * A)
                # rake soffit (sloped underside) from the gable wall to the rake board
                ns = -(sb * sp * Bv + cp * Z)
                mb.poly([w(aw, Bx, Ze - FASCIA), w(ao, Bx, Ze - FASCIA), w(ao, Bm, Zr - FASCIA),
                         w(aw, Bm, Zr - FASCIA)], 'trim', trim_t, ns)
    # caps -------------------------------------------------------------------------
    if lod in ('far', 'xfar'):
        return
    lines = []
    if ar1 - ar0 > 0.05:
        lines.append((w(ar0, Bm, Zr), w(ar1, Bm, Zr)))
    if g['ends'][0] == 'hip':
        lines += [(w(ao0, B0, Ze), w(ar0, Bm, Zr)), (w(ao0, B1, Ze), w(ar0, Bm, Zr))]
    if g['ends'][1] == 'hip':
        lines += [(w(ao1, B0, Ze), w(ar1, Bm, Zr)), (w(ao1, B1, Ze), w(ar1, Bm, Zr))]
    if rm == 'tile' and lod == 'near':
        for k in (0, 1):
            if g['ends'][k] == 'gable':
                ao = g['ao'][k]
                lines += [(w(ao, B0, Ze), w(ao, Bm, Zr)), (w(ao, B1, Ze), w(ao, Bm, Zr))]
    for (pa, pb) in lines:
        _cap(mb, pa, pb, rm, rt, lod)


def _eave_course(mb, pts, nn, rt, insets, depth=0.3, per_tile=4):
    """3-D first course of S-tiles along the eave edge pts[0]->pts[1] of a roof plane."""
    E0 = np.asarray(pts[0], np.float64)
    E1 = np.asarray(pts[1], np.float64)
    L = np.linalg.norm(E1 - E0)
    if L < 0.6:
        return
    u = (E1 - E0) / L
    nn = _unit(nn)
    v = np.cross(nn, u)
    off = mb.off['tile'][0]
    # tile-phase aligned samples so the geometry lines up with the texture columns
    ph = (off * 12.0) % 1.0                       # s = frac(x / 0.3 + ph)
    ss = (np.arange(per_tile) + 0.5) / per_tile * 1.0 + 0.28 - 0.5 / per_tile
    xs = []
    k0 = -1
    while True:
        base = (k0 - ph) * 0.3
        for sv in ss:
            xs.append(base + sv * 0.3)
        k0 += 1
        if base > L + 0.3:
            break
    xs = np.array(sorted(x for x in xs if 0.0 < x < L))
    xs = np.concatenate([[0.0], xs, [L]])
    sv = (xs / 0.3 + ph) % 1.0
    hf = 0.022 + 0.075 * _tile_profile(sv)
    hb = 0.006 + 0.075 * _tile_profile(sv)
    xb = np.clip(xs, insets[0], L - insets[1])
    F = [E0 + x * u + h * nn for x, h in zip(xs, hf)]
    B = [E0 + x * u + depth * v + h * nn for x, h in zip(xb, hb)]
    P = np.array(F + B)
    m = len(xs)
    faces, uvs, nrms = [], [], []
    for i in range(m - 1):
        f = [i, i + 1, m + i + 1, m + i]
        faces.append(f)
        uvs.append(mb._uv(P[f], 'tile', nn, origin=E0))
        nrms.append(nn)
    mb.grid(P, 'tile', rt, faces, uvs, nrms, smooth=True)
    dark = np.asarray(rt) * 0.72          # open tile ends / clay bird-stops, shaded by the course above
    for i in range(m - 1):
        q = [E0 + xs[i] * u, E0 + xs[i + 1] * u, F[i + 1], F[i]]
        mb.poly(q, 'tile', dark, -v, origin=E0)


def _cap(mb, pa, pb, rm, rt, lod):
    d = pb - pa
    L = np.linalg.norm(d)
    if L < 0.05:
        return
    t = d / L
    up = _unit(Z - (Z @ t) * t)
    if rm == 'tile':
        r, hgt, lift = 0.125, 0.10, 0.035
    else:
        r, hgt, lift = 0.16, 0.035, 0.01
    if lod == 'near':
        th = np.linspace(-0.12, np.pi + 0.12, 7)
        prof = [(-r * math.cos(a), lift + hgt * math.sin(a)) for a in th]
        prof = [(prof[0][0], -0.02)] + prof + [(prof[-1][0], -0.02)]
    else:
        prof = [(-r, -0.02), (-r * 0.7, lift + hgt * 0.7), (0.0, lift + hgt), (r * 0.7, lift + hgt * 0.7),
                (r, -0.02)]
    tl = TILE[rm]
    if rm == 'tile':
        def uva(i, i2, acc):
            # wrap the crest region of one tile column around the cap
            tot = acc[-1]
            return ((0.084 + 0.15 * acc[i] / tot) / tl, (0.084 + 0.15 * acc[i2] / tot) / tl)
    else:
        def uva(i, i2, acc):
            return (acc[i] / tl, acc[i2] / tl)
    mb.sweep(pa - t * 0.02, pb + t * 0.02, up, prof, rm, rt, closed=False, caps=False, uv_around=uva,
             smooth=lod == 'near')
    # end plugs so the cap is not hollow when seen along its axis
    if lod == 'near':
        side = np.cross(t, up)
        for (p, s) in ((pa - t * 0.02, -t), (pb + t * 0.02, t)):
            pts = [p + a * side + b * up for (a, b) in prof]
            mb.poly(pts, rm, rt * 0.7, s)


def _emit_gutters(mb, P, b):
    g = _roof_geom(b)
    T = P['tints']
    gt = T['gutter'] if b['roof']['mat'] != 'tile' else np.asarray(T.get('fascia', T['trim'])) * _lin(0.88)
    Ze = g['Ze']
    w = lambda a, bb, z: _L2W(g, a, bb, z)
    runs = []
    for (Bx, sgn) in ((g['B0'], -1), (g['B1'], 1)):
        runs.append((g['ao'][0], g['ao'][1], Bx, sgn, 'side'))
    for (a0, a1, Bx, sgn, kind) in runs:
        n = sgn * g['B']
        p0 = w(a0, Bx, 0.0)
        p1 = w(a1, Bx, 0.0)
        U = _unit(p1 - p0)
        # K-style profile in (out, up) relative to the fascia face at Ze
        prof = [(0.0, Ze - 0.17), (0.11, Ze - 0.17), (0.125, Ze - 0.10), (0.14, Ze - 0.03),
                (0.12, Ze - 0.025), (0.11, Ze - 0.09)]
        pts0 = [p0 + o * n + z * Z for (o, z) in prof]
        pts1 = [p1 + o * n + z * Z for (o, z) in prof]
        for i in range(len(prof) - 1):
            q = [pts0[i], pts0[i + 1], pts1[i + 1], pts1[i]]
            seg = np.array(prof[i + 1]) - np.array(prof[i])
            nn2 = np.array([seg[1], -seg[0]])
            nrm = nn2[0] * n + nn2[1] * Z
            # orient outward/downward (away from the gutter interior at (0.06, Ze-0.08))
            mid = 0.5 * (np.array(prof[i]) + np.array(prof[i + 1]))
            if np.dot(nn2, mid - np.array([0.06, Ze - 0.08])) < 0:
                nrm = -nrm
            mb.poly(q, 'metal', gt, nrm)
        mb.poly(pts0[:4], 'metal', gt, -U)
        mb.poly(pts1[:4], 'metal', gt, U)
    # hip-end gutters
    for k in (0, 1):
        if g['ends'][k] != 'hip':
            continue
        ao = g['ao'][k]
        sgn = -1 if k == 0 else 1
        n = sgn * g['A']
        p0 = w(ao, g['B0'], 0.0)
        p1 = w(ao, g['B1'], 0.0)
        mb.poly([p0 + 0.12 * n + (Ze - 0.17) * Z, p1 + 0.12 * n + (Ze - 0.17) * Z,
                 p1 + 0.13 * n + (Ze - 0.03) * Z, p0 + 0.13 * n + (Ze - 0.03) * Z], 'metal', gt, n)
        mb.poly([p0 + (Ze - 0.17) * Z, p1 + (Ze - 0.17) * Z, p1 + 0.12 * n + (Ze - 0.17) * Z,
                 p0 + 0.12 * n + (Ze - 0.17) * Z], 'metal', gt, -Z)
    # downspouts at the outer ends of the B0 / B1 runs (where the wall corner is exposed)
    for (Bx, bw, sgn) in ((g['B0'], g['b0'], -1), (g['B1'], g['b1'], 1)):
        for (aw, sa) in ((g['a0'], 1), (g['a1'], -1)):
            if g['ends'][0 if sa > 0 else 1] == 'wall':
                continue
            a = aw + sa * 0.25
            n = sgn * g['B']
            top = w(a, Bx, Ze - 0.17) + 0.06 * n
            p_wall = w(a, bw, 0.0) + 0.055 * n
            path = [top, top - 0.12 * Z, p_wall + (Ze - 0.62) * Z, p_wall + (Ze - 0.8) * Z,
                    p_wall + 0.35 * Z, p_wall + 0.12 * Z + 0.28 * n]
            mb.tube(path, 0.042, 4, 'metal', gt, angle0=math.pi / 4, smooth=False, cap0=False)


def _emit_chimney(mb, P, b, lod):
    if P['chimney']:
        _chimney_stack(mb, P, b, P['chimney'], b['H'], lod)
    if P.get('chimney_ext'):   # v6 hero: an exterior stack standing on the ground against a wall
        _chimney_stack(mb, P, b, P['chimney_ext'], STEM_TOP, lod)


def _chimney_stack(mb, P, b, box, z0, lod):
    x0, x1, y0, y1 = box
    T = P['tints']
    # code rule: 0.6 m above any roof within 3 m, so chimneys near the ridge rise above it
    gx, gy = np.meshgrid(np.linspace(x0 - 3.0, x1 + 3.0, 9), np.linspace(y0 - 3.0, y1 + 3.0, 9))
    top = max(_roof_z(B, x, y) for B in P['blocks'] for x, y in zip(gx.ravel(), gy.ravel()))
    top = max(top, max(_roof_z(b, x, y) for x in (x0, x1) for y in (y0, y1)) + 0.35)
    zt = top + 0.65
    mat = 'stucco' if P['style'] != 'sided_2story' else ('siding' if P['mix'] == 'all' else 'stucco')
    tint = T['stucco'] if mat == 'stucco' else T['siding']
    mb.box(x0, x1, y0, y1, z0, zt, mat, tint, skip=('-z',))
    if lod == 'far':
        return
    e = 0.06
    mb.box(x0 - e, x1 + e, y0 - e, y1 + e, zt, zt + 0.09, 'trim', T['trim'], skip=())
    if lod == 'near':
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        mb.box(cx - 0.22, cx + 0.22, cy - 0.22, cy + 0.22, zt + 0.09, zt + 0.42, 'metal', T['metal_dark'],
               skip=('-z',))
        mb.box(cx - 0.3, cx + 0.3, cy - 0.3, cy + 0.3, zt + 0.42, zt + 0.47, 'metal', T['metal_dark'])


def _emit_porch(mb, P, lod):
    pc = P['porch']
    if not pc:
        return
    T = P['tints']
    x0, x1, y0, y1, zt = pc['x0'], pc['x1'], pc['y0'], pc['y1'], pc['zt']
    pitch = math.radians(18)
    zf = zt - (y1 - y0) * math.tan(pitch)
    ov = 0.2
    rm = P['roofmat'] if P['roofmat'] == 'shingle' else 'tile'
    # roof plane
    pts = [(x0 - ov, y0 - ov, zf - ov * math.tan(pitch)), (x1 + ov, y0 - ov, zf - ov * math.tan(pitch)),
           (x1 + ov, y1, zt), (x0 - ov, y1, zt)]
    nn = _unit(np.array([0.0, -math.sin(pitch), math.cos(pitch)]))
    mb.poly(pts, rm, T['roof'], nn, origin=pts[0])
    zfe = zf - ov * math.tan(pitch)
    # fascia front & sides
    mb.poly([(x0 - ov, y0 - ov, zfe - 0.2), (x1 + ov, y0 - ov, zfe - 0.2), (x1 + ov, y0 - ov, zfe),
             (x0 - ov, y0 - ov, zfe)], 'trim', T['trim'], -YA)
    for (xx, s) in ((x0 - ov, -1), (x1 + ov, 1)):
        mb.poly([(xx, y0 - ov, zfe - 0.2), (xx, y1, zt - 0.2), (xx, y1, zt), (xx, y0 - ov, zfe)],
                'trim', T['trim'], s * XA)
    # ceiling
    mb.poly([(x0 - ov, y0 - ov, zfe - 0.2), (x1 + ov, y0 - ov, zfe - 0.2), (x1 + ov, y1, zt - 0.2),
             (x0 - ov, y1, zt - 0.2)], 'trim', T['trim'] * 0.9, -Z)
    if lod == 'far':
        return
    # beam + columns
    zb = zfe - 0.2
    mb.box(x0 + 0.05, x1 - 0.05, y0 - 0.02, y0 + 0.2, zb - 0.28, zb, 'trim', T['trim'], skip=('+z',))
    if pc['cols']:
        for xc in (x0 + 0.2, x1 - 0.2):
            mb.box(xc - 0.11, xc + 0.11, y0 - 0.0, y0 + 0.22, 0.0, zb - 0.28, 'trim', T['trim'], skip=('-z', '+z'))
            if lod == 'near':
                mb.box(xc - 0.16, xc + 0.16, y0 - 0.05, y0 + 0.27, 0.0, 0.35, 'trim', T['trim'], skip=('-z',))
                mb.box(xc - 0.15, xc + 0.15, y0 - 0.04, y0 + 0.26, zb - 0.4, zb - 0.28, 'trim', T['trim'])
    # stoop
    mb.box(x0, x1, y0, y1, -0.6, 0.0, 'concrete', T['concrete'], skip=('-z', '+y'))


def _emit_pent(mb, P, lod):
    """Single-slope tile skirt roof on the main front (see _plan); all LODs keep its silhouette."""
    pe = P.get('pent')
    if not pe:
        return
    T = P['tints']
    rt = T['roof']
    x0, x1, y, zt, dep, pit = pe['x0'], pe['x1'], pe['y'], pe['zt'], pe['dep'], pe['pitch']
    ze = zt - dep * math.tan(pit)
    fz = PENT_FASCIA
    sp, cp = math.sin(pit), math.cos(pit)
    nn = np.array([0.0, -sp, cp])
    pts = [np.array(q, np.float64) for q in ((x0, y - dep, ze), (x1, y - dep, ze), (x1, y, zt), (x0, y, zt))]
    mb.poly(pts, 'tile', rt, nn, origin=pts[0])
    fas = T.get('fascia', T['trim'])
    mb.poly([(x0, y - dep, ze - fz), (x1, y - dep, ze - fz), (x1, y - dep, ze), (x0, y - dep, ze)], 'trim', fas, -YA)
    for (xx, sg) in ((x0, -1), (x1, 1)):
        mb.poly([(xx, y - dep, ze - fz), (xx, y, zt - fz), (xx, y, zt), (xx, y - dep, ze)], 'trim', fas, sg * XA)
    if lod == 'far':
        return
    mb.poly([(x0, y - dep, ze - fz), (x1, y - dep, ze - fz), (x1, y, zt - fz), (x0, y, zt - fz)], 'trim',
            T['trim'], np.array([0.0, sp, -cp]))
    if lod == 'near':
        _eave_course(mb, pts, nn, rt, (0.0, 0.0), depth=0.28, per_tile=3)
        # flashing / cap course where the skirt meets the wall
        _cap(mb, pts[3] + np.array([0.0, -0.06, 0.0]), pts[2] + np.array([0.0, -0.06, 0.0]), 'tile', rt, lod)


def _emit_driveway(mb, P):
    """6 m apron in front of the garage. On a downhill lot its sides become a raised pad, so below a
    15 cm slab edge they are faced like the house's stem wall (a stucco retaining podium), not as a
    bare concrete block."""
    gx0, gx1, gy = P['garage_span']
    T = P['tints']
    x0, x1, y0, y1 = gx0 - 0.5, gx1 + 0.5, gy - 6.0, gy
    zt0, zt1 = 0.03 - 0.24, 0.03          # 4 % fall away from the garage
    zb = -2.5                             # deep enough to meet terrain falling away downhill
    e = 0.15                              # exposed slab edge
    ct, st = T['concrete'], T.get('stem', T['concrete'])
    sm = 'stucco' if 'stem' in T else 'concrete'
    mb.poly([(x0, y0, zt0), (x1, y0, zt0), (x1, y1, zt1), (x0, y1, zt1)], 'concrete', ct, Z)
    mb.poly([(x0, y0, zt0 - e), (x1, y0, zt0 - e), (x1, y0, zt0), (x0, y0, zt0)], 'concrete', ct, -YA)
    mb.poly([(x0, y0, zb), (x1, y0, zb), (x1, y0, zt0 - e), (x0, y0, zt0 - e)], sm, st, -YA)
    for (xx, nn) in ((x0, -XA), (x1, XA)):
        mb.poly([(xx, y1, zt1 - e), (xx, y0, zt0 - e), (xx, y0, zt0), (xx, y1, zt1)], 'concrete', ct, nn)
        mb.poly([(xx, y1, zb), (xx, y0, zb), (xx, y0, zt0 - e), (xx, y1, zt1 - e)], sm, st, nn)


def _emit_vents(mb, P, planes):
    T = P['tints']
    if not planes:
        return
    for (pu, pv, pk) in P['vents']:
        pts, nn, rm = planes[int(pk * len(planes)) % len(planes)]
        pts = np.array(pts)
        u = _unit(pts[1] - pts[0])
        v = np.cross(nn, u)
        # point inside the plane polygon: barycentric-ish blend towards the far vertices
        c = pts.mean(0)
        p = pts[0] + (c - pts[0]) * (0.35 + 0.5 * pv) + (pts[1] - pts[0]) * (pu - 0.5) * 0.4
        if rm == 'shingle':
            mb.obox(p + nn * 0.07, u, v, nn, 0.22, 0.22, 0.08, 'metal', T['metal_dark'], skip=('-z',))
        else:
            mb.tube([p - nn * 0.05, p + Z * 0.38], 0.045, 6, 'metal', T['metal_dark'], cap0=False)


def _emit_patio(mb, P):
    """Patio cover on the back of the main block: a thin roof falling toward the yard on two or
    three posts (only its edge and top show over a back fence)."""
    pa = P.get('patio')
    if not pa:
        return
    x0, x1, dep, zw, t = pa
    b = P['blocks'][0]
    y0, y1 = b['y1'], b['y1'] + dep
    zo, th = zw - 0.22, 0.14
    sl = math.atan2(zw - zo, dep)
    mb.poly([(x0, y0, zw), (x1, y0, zw), (x1, y1, zo), (x0, y1, zo)], 'trim', t * PATIO_TOP,
            np.array([0.0, math.sin(sl), math.cos(sl)]))
    mb.poly([(x0, y0, zw - th), (x1, y0, zw - th), (x1, y1, zo - th), (x0, y1, zo - th)], 'trim', t * 0.8, -Z)
    mb.poly([(x0, y1, zo - th), (x1, y1, zo - th), (x1, y1, zo), (x0, y1, zo)], 'trim', t, YA)
    for (xx, nn) in ((x0, -XA), (x1, XA)):
        mb.poly([(xx, y0, zw - th), (xx, y1, zo - th), (xx, y1, zo), (xx, y0, zw)], 'trim', t, nn)
    n = 3 if x1 - x0 > 5.0 else 2
    for xp in np.linspace(x0 + 0.25, x1 - 0.25, n):
        mb.box(xp - 0.05, xp + 0.05, y1 - 0.3, y1 - 0.2, 0.0, zo - th, 'trim', t * 0.95, skip=('-z', '+z'))


def _emit_ac(mb, P, b):
    side, f = P['ac']
    T = P['tints']
    x = b['x1'] + 0.75 if side > 0 else b['x0'] - 0.75
    y = b['y0'] + (b['y1'] - b['y0']) * f
    mb.box(x - 0.5, x + 0.5, y - 0.5, y + 0.5, -0.5, 0.06, 'concrete', T['concrete'], skip=('-z',))
    mb.box(x - 0.38, x + 0.38, y - 0.38, y + 0.38, 0.06, 0.9, 'metal', T['metal_ac'], skip=('-z',))
    mb.box(x - 0.3, x + 0.3, y - 0.3, y + 0.3, 0.9, 0.93, 'metal', T['metal_dark'], skip=('-z',))


def _emit_solar(mb, P, planes):
    T = P['tints']
    for pts, nn, rm in planes:
        if nn[1] < 0.3 and abs(nn[0]) < 0.3:
            continue
        pts = np.array(pts)
        if len(pts) != 4:
            continue
        u = _unit(pts[1] - pts[0])
        v = np.cross(nn, u)
        L = np.linalg.norm(pts[1] - pts[0])
        up = (pts[3] - pts[0]) @ v
        if L < 7 or up < 3.5:
            continue
        c = pts[0] + u * L * 0.5 + v * up * 0.45 + nn * 0.1
        mb.obox(c, u, v, nn, min(L * 0.3, 4.2), 1.6, 0.04, 'glass', _lin((0.06, 0.07, 0.10)), skip=('-z',))
        return


def make_house(style: str, seed: int, lod: str = 'near', *, driveway: bool = False, first_row=None,
               hero: bool = False, dark_roof: bool = False) -> bpy.types.Mesh:
    """Build one house mesh. Origin: footprint centre at ground-floor level; front faces -Y.
    first_row: paint seed of a first-row house (v5 first-row palette, weathering, patio cover, v6
    garage door; the plan, from ``seed``, is unchanged); hero: the photo's tile-roofed house (light
    grey, plain tile, v6 camera-facing wing / projection / chimneys); dark_roof: DARK_ROOF colours."""
    if lod not in LODS:
        raise ValueError(f'lod must be one of {LODS}')
    P = _plan(style, int(seed), first_row, hero, dark_roof)
    mb = _MB(seed=int(seed) * 31 + _sid(style) % 1000)
    planes = []
    if lod == 'xfar':
        for b in P['blocks']:
            _emit_walls_xfar(mb, P, b)
            _emit_roof(mb, P, b, 'xfar', planes)
            _emit_gables(mb, P, b, 'far')
        _emit_chimney(mb, P, P['blocks'][0], 'far')
        _emit_pent(mb, P, 'far')
        me = mb.build(f'House|{style}|s{seed}|{lod}', HOUSE_KEYS)
        zs = np.array([v.co.z for v in me.vertices])
        me['footprint'] = (float(P['footprint'][0]), float(P['footprint'][1]))
        me['height'] = float(zs.max()) if len(zs) else 0.0
        me['style'], me['seed'], me['lod'] = style, int(seed), lod
        gx0, gx1, gy = P['garage_span']
        me['driveway_span'] = (float(gx0), float(gx1), float(gy))
        return me
    for b in P['blocks']:
        _emit_walls(mb, P, b, lod)
        _emit_roof(mb, P, b, lod, planes)
        _emit_gables(mb, P, b, lod)
        if lod == 'near' and b['role'] in ('main', 'garage', 'wing', 'proj'):
            _emit_gutters(mb, P, b)
    main = P['blocks'][0]
    _emit_chimney(mb, P, main, lod)
    _emit_porch(mb, P, lod)
    _emit_pent(mb, P, lod)
    if lod == 'near':
        _emit_vents(mb, P, planes)
        _emit_ac(mb, P, main)
        _emit_patio(mb, P)
        _emit_coach_lights(mb, P)
    if P['solar'] and lod != 'far':
        _emit_solar(mb, P, planes)
    if driveway:
        _emit_driveway(mb, P)
    me = mb.build(f'House|{style}|s{seed}|{lod}', HOUSE_KEYS)
    zs = np.array([v.co.z for v in me.vertices])
    me['footprint'] = (float(P['footprint'][0]), float(P['footprint'][1]))
    me['height'] = float(zs.max()) if len(zs) else 0.0
    me['style'] = style
    me['seed'] = int(seed)
    me['lod'] = lod
    gx0, gx1, gy = P['garage_span']
    me['driveway_span'] = (float(gx0), float(gx1), float(gy))
    return me


# =============================================================================== props
def _prop_streetlight(mb, seed, kw):
    r = _rng(seed, 501)
    H = float(kw.get('height', 8.5))
    arm = float(kw.get('arm', 2.4))
    tg = np.ones(3) * 0.62          # v3: weathered, darker galvanised steel (photo's pole reads dark)
    head_t = _lin((0.70, 0.70, 0.68)) / _lin(0.62)
    # concrete-coloured anchor base cover + pole
    mb.tube([(0, 0, -0.3), (0, 0, 0.32)], [0.17, 0.155], 12, 'pmetal', tg * 0.9, cap0=False)
    mb.poly([(0.155 * math.cos(a), 0.155 * math.sin(a), 0.32) for a in np.linspace(0, 2 * np.pi, 13)[:-1]],
            'pmetal', tg * 0.9, Z)
    zs = np.linspace(0.32, H, 9)
    rad = 0.105 + (0.062 - 0.105) * (zs - zs[0]) / (H - zs[0])
    mb.tube(np.stack([np.zeros_like(zs), np.zeros_like(zs), zs], 1), rad, 12, 'pmetal', tg, cap0=False)
    mb.tube([(0, 0, H), (0, 0, H + 0.08)], [0.066, 0.05], 12, 'pmetal', tg, cap0=False)
    # straight mast arm angled up (+X) with a slip-fitter (as on the photo's pole)
    t = np.linspace(0, 1, 9)
    ax = arm * t
    az = (H - 0.75) + 0.62 * t
    path = np.stack([ax, np.zeros_like(t), az], 1)
    path[0] = (0.0, 0.0, H - 0.75)
    mb.tube(path, np.linspace(0.05, 0.036, 9), 8, 'pmetal', tg, cap0=False)
    tip = path[-1]
    # cobra-head luminaire: lofted ellipse sections along +X
    n = 10
    xs = np.linspace(0.0, 0.78, n)
    prof_w = 0.17 * np.sin(np.clip(xs / 0.78, 0, 1) * np.pi * 0.92 + 0.12) + 0.02
    prof_h = 0.09 * np.sin(np.clip(xs / 0.78, 0, 1) * np.pi * 0.95 + 0.1) + 0.015
    ring = 10
    Pp = []
    for i in range(n):
        for j in range(ring):
            a = 2 * np.pi * j / ring
            yy = prof_w[i] * math.cos(a)
            zz = prof_h[i] * math.sin(a)
            zz = zz if zz > 0 else zz * 0.35
            Pp.append((tip[0] + xs[i] - 0.05, yy, tip[2] + zz - 0.02))
    Pp = np.array(Pp)
    faces, uvs, nrms = [], [], []
    for i in range(n - 1):
        for j in range(ring):
            j2 = (j + 1) % ring
            f = [i * ring + j, i * ring + j2, (i + 1) * ring + j2, (i + 1) * ring + j]
            faces.append(f)
            uvs.append([(j / ring, xs[i]), ((j + 1) / ring, xs[i]), ((j + 1) / ring, xs[i + 1]), (j / ring, xs[i + 1])])
            c = np.array([tip[0] + 0.5 * (xs[i] + xs[i + 1]) - 0.05, 0.0, tip[2] - 0.02])
            nrms.append(Pp[f].mean(0) - c)
    mb.grid(Pp, 'pmetal', head_t, faces, uvs, nrms, smooth=True)
    mb.poly(Pp[:ring], 'pmetal', head_t, -XA)
    mb.poly(Pp[-ring:], 'pmetal', head_t, XA)
    # flat lens under the head
    lens = [(tip[0] + 0.12, -0.11, tip[2] - 0.035), (tip[0] + 0.62, -0.09, tip[2] - 0.035),
            (tip[0] + 0.62, 0.09, tip[2] - 0.035), (tip[0] + 0.12, 0.11, tip[2] - 0.035)]
    mb.poly(lens, 'pmetal', _lin((0.80, 0.80, 0.78)) / _lin(0.62), -Z)
    # photocell
    mb.tube([(tip[0] + 0.3, 0, tip[2] + 0.06), (tip[0] + 0.3, 0, tip[2] + 0.14)], 0.035, 8, 'pmetal',
            _lin((0.25, 0.25, 0.25)) / _lin(0.62), cap0=False)
    # hand hole cover near the base
    mb.obox((0.0, -0.104, 0.75), XA, -YA, Z, 0.045, 0.006, 0.09, 'pmetal', tg * 0.85, skip=('-y',))
    return H


def _prop_chainlink(mb, seed, kw):
    L = float(kw.get('length', 12.0))
    Hf = float(kw.get('height', 1.8))
    barbed = bool(kw.get('barbed', False))
    tg = np.ones(3)
    nb = max(1, int(math.ceil(L / 3.0)))
    xs = np.linspace(0, L, nb + 1)
    for i, x in enumerate(xs):
        term = i in (0, nb)
        r = 0.045 if term else 0.03
        top = Hf + (0.05 if not barbed else 0.0)
        mb.tube([(x, 0, -0.05), (x, 0, top)], r, 8, 'pmetal', tg, cap0=False, cap1=False)
        # dome cap
        mb.tube([(x, 0, top), (x, 0, top + 0.03), (x, 0, top + 0.05)], [r + 0.006, r + 0.004, 0.012], 8,
                'pmetal', tg, cap0=False)
        if barbed:
            p0 = np.array([x, 0, Hf])
            p1 = p0 + np.array([0, -0.32, 0.32])
            mb.tube([p0, p1], 0.012, 4, 'pmetal', tg)
    mb.tube([(0, 0, Hf - 0.04), (L, 0, Hf - 0.04)], 0.021, 8, 'pmetal', tg)
    # mesh card (double sided)
    pts = [(0, 0, 0.03), (L, 0, 0.03), (L, 0, Hf - 0.03), (0, 0, Hf - 0.03)]
    mb.poly(pts, 'chain', tg, -YA)
    if barbed:
        for k in range(3):
            off = 0.1 * (k + 1)
            mb.tube([(0, -off, Hf + off), (L, -off, Hf + off)], 0.004, 4, 'pmetal', tg * 0.7, cap0=False,
                    cap1=False)
    return Hf + 0.05


# sRGB board colours of the first row's back fences, lot by lot: sun-greyed (the photo's fence line
# over the bank: 74, 64, 68 sRGB at dusk), silver-weathered, grey-brown, brown, newer cedar, dark stain
FENCE_TONES = [(0.53, 0.55, 0.60), (0.50, 0.48, 0.45), (0.53, 0.47, 0.41), (0.47, 0.38, 0.31),
               (0.60, 0.46, 0.34), (0.38, 0.31, 0.26)]
FENCE_TONE_P = (0.45, 0.25, 0.12, 0.08, 0.05, 0.05)
# v6 lite back fences: board strips per 2.44 m panel, post shade (posts read as a darker rhythm in the
# photo's fence), how far posts stand proud of the boards, and the styles build_first_row_fence picks
FENCE_STRIPS = 7
FENCE_POST_SHADE = -0.32
FENCE_POST_PROUD = 0.07
FENCE_LATTICE = 0.30      # 'lattice': a lighter lattice band on top of the boards (m)
FENCE_STYLES = ('plain', 'plain', 'shadowbox', 'lattice', 'old')


def _prop_wood_fence(mb, seed, kw):
    L = float(kw.get('length', 12.0))
    Hf = float(kw.get('height', 1.8))
    r = _rng(seed, 503)
    base = np.array([0.53, 0.47, 0.41]) if r.random() < 0.6 else np.array([0.47, 0.38, 0.31])
    if kw.get('weathered'):   # v5: sun-greyed boards (the photo's back fence line over the bank)
        base = np.array(FENCE_TONES[0])
    if kw.get('tone') is not None:   # v5: the first row's back fences, lot by lot
        base = np.array(FENCE_TONES[int(kw['tone']) % len(FENCE_TONES)])
    np_ = max(1, int(math.ceil(L / 2.44)))
    xs = np.linspace(0, L, np_ + 1)

    def wt(j=0.0):
        return _tint(np.clip(base * (1.0 + j), 0, 1), 'wood')
    if kw.get('lite'):
        # v5 back fences (seen from 110 m+, only from the -Y side): posts, a board face split into
        # strips of unevenly weathered / replaced boards, cap board. ~1/8 of the full fence.
        # v6: level panels stepping down a slope (``steps``: each panel's bottom z), a lot-wide
        # ``shade``, a ``style`` (FENCE_STYLES), darker posts proud of the boards, per-panel drift
        # and a few replaced (or, on 'old' fences, missing) boards: not one flat grey band.
        steps = kw.get('steps')
        if steps is not None:
            np_ = len(steps)
            xs = np.linspace(0, L, np_ + 1)
        else:
            steps = [0.0] * np_
        base = base * float(kw.get('shade', 1.0))
        style = kw.get('style', 'plain')
        lat = FENCE_LATTICE if style == 'lattice' else 0.0
        zb = np.asarray(steps, np.float64)
        for i, x in enumerate(xs):
            nb = [zb[j] for j in (i - 1, i) if 0 <= j < np_]
            mb.box(x - 0.045, x + 0.045, -0.075, 0.0, min(nb) - 0.1, max(nb) + Hf + FENCE_POST_PROUD,
                   'wood', wt(FENCE_POST_SHADE), skip=('-z', '+y'))
        for i in range(np_):
            z0 = zb[i]
            drift = r.normal(0, 0.05) + (0.12 if r.random() < 0.08 else 0.0)   # a replaced panel
            us = np.linspace(xs[i] + 0.045, xs[i + 1] - 0.045, FENCE_STRIPS + 1)
            zt = z0 + Hf - lat
            for k in range(FENCE_STRIPS):
                j = drift + r.normal(0, 0.09) + (0.18 if r.random() < 0.06 else 0.0)
                if style == 'old' and r.random() < 0.07:
                    continue                                   # a missing board
                yb = -0.03
                if style == 'shadowbox' and k % 2:
                    yb, j = -0.012, j - 0.14                   # the inset boards of a shadow-box fence
                z1 = zt - 0.01 + r.uniform(-0.03, 0.02)
                if style == 'old':
                    z1 -= r.uniform(0.0, 0.08)                 # ragged, shrunk board tops
                mb.poly([(us[k], yb, z0 + 0.03), (us[k + 1], yb, z0 + 0.03), (us[k + 1], yb, z1), (us[k], yb, z1)],
                        'wood', wt(j), -YA)
            if lat:
                mb.poly([(xs[i], -0.04, zt), (xs[i + 1], -0.04, zt), (xs[i + 1], -0.04, zt + 0.05), (xs[i], -0.04, zt + 0.05)],
                        'wood', wt(-0.18), -YA)
                mb.poly([(us[0], -0.02, zt + 0.05), (us[-1], -0.02, zt + 0.05), (us[-1], -0.02, zt + lat), (us[0], -0.02, zt + lat)],
                        'wood', wt(drift + 0.10), -YA)
            mb.box(xs[i] - 0.05, xs[i + 1] + 0.05, -0.08, 0.0, z0 + Hf - 0.01, z0 + Hf + 0.03, 'wood', wt(drift - 0.08),
                   skip=('-x', '+x', '+y', '-z'))
        return float(zb.max()) + Hf + FENCE_POST_PROUD
    for x in xs:
        mb.box(x - 0.045, x + 0.045, -0.045, 0.045, -0.1, Hf + 0.02, 'wood', wt(-0.1), skip=('-z',))
    # rails (behind the boards on alternate sides)
    for z in (0.25, Hf * 0.52, Hf - 0.18):
        mb.box(0, L, -0.02, 0.02, z - 0.045, z + 0.045, 'wood', wt(-0.05), skip=('-x', '+x'))
    # good-neighbour boards alternating sides
    bw = 0.14
    step = 0.21
    x = 0.02
    side = -1
    while x + bw < L - 0.01:
        j = r.normal(0, 0.06)
        y0, y1 = (-0.036, -0.02) if side < 0 else (0.02, 0.036)
        z0 = 0.04 + r.uniform(0, 0.03)
        mb.box(x, x + bw, y0, y1, z0, Hf - 0.01, 'wood', wt(j), skip=('+z',))
        x += step / 2 + 0.0
        side = -side
    # cap board
    mb.box(-0.05, L + 0.05, -0.07, 0.07, Hf - 0.01, Hf + 0.03, 'wood', wt(-0.08))
    return Hf + 0.03


def _prop_retaining(mb, seed, kw):
    L = float(kw.get('length', 8.0))
    h = float(kw.get('height', 1.2))
    t = _tint((0.66, 0.62, 0.55), 'block')
    mb.box(0, L, 0.0, 0.2, -0.3, h, 'block', t, skip=('-z', '+z'))
    mb.box(-0.02, L + 0.02, -0.03, 0.23, h, h + 0.1, 'block', t * 0.95, skip=('-z',))
    mb.poly([(0, -0.03, h), (L, -0.03, h), (L, 0.0, h), (0, 0.0, h)], 'block', t * 0.8, -Z)
    return h + 0.1


def _prop_utility_pole(mb, seed, kw):
    r = _rng(seed, 504)
    H = float(kw.get('height', 11.0))
    wt = _tint((0.33, 0.27, 0.22), 'wood')
    zs = np.linspace(-0.2, H, 7)
    rad = 0.16 + (0.11 - 0.16) * (zs + 0.2) / (H + 0.2)
    lean = np.array([r.normal(0, 0.006), r.normal(0, 0.006)])
    path = np.stack([lean[0] * zs, lean[1] * zs, zs], 1)
    mb.tube(path, rad, 10, 'wood', wt, cap0=False)
    top = path[-1]
    za = H - 0.6
    ca = top + np.array([0, 0, -0.6])
    mb.box(ca[0] - 1.22, ca[0] + 1.22, ca[1] - 0.16, ca[1] - 0.05, za - 0.11, za, 'wood', wt * 1.1)
    for s in (-1, 1):
        p0 = ca + np.array([0, -0.12, -0.75])
        p1 = ca + np.array([s * 0.7, -0.12, -0.12])
        mb.tube([p0, p1], 0.02, 4, 'pmetal', np.ones(3) * 0.8)
    ins_t = _lin((0.55, 0.56, 0.56)) / _lin(0.62)
    for x in (-1.05, -0.35, 0.35, 1.05):
        b = ca + np.array([x, -0.105, 0.0])
        mb.tube([b, b + Z * 0.06, b + Z * 0.08, b + Z * 0.14, b + Z * 0.16, b + Z * 0.22],
                [0.03, 0.03, 0.055, 0.045, 0.06, 0.035], 8, 'pmetal', ins_t, cap0=False)
    if bool(kw.get('transformer', r.random() < 0.4)):
        c = top + np.array([0, -0.45, -2.6])
        mb.tube([c - Z * 0.6, c + Z * 0.5], 0.28, 12, 'pmetal', _lin((0.55, 0.57, 0.56)) / _lin(0.62))
        mb.box(c[0] - 0.05, c[0] + 0.05, c[1] + 0.25, c[1] + 0.34, c[2] - 0.3, c[2] + 0.3, 'pmetal',
               np.ones(3) * 0.6)
    return H


_PROPS = {'streetlight': _prop_streetlight, 'chainlink_fence': _prop_chainlink,
          'wood_fence': _prop_wood_fence, 'retaining_wall': _prop_retaining,
          'utility_pole': _prop_utility_pole}


def make_prop(kind: str, seed: int = 0, **kw) -> bpy.types.Mesh:
    """Street props. Origin at the base; fences/walls run along +X from the origin and face -Y.

    kw: streetlight(height=8.5, arm=2.4 [arm points +X]); chainlink_fence(length=12, height=1.8,
    barbed=False); wood_fence(length=12, height=1.8, weathered=False, tone=None, lite=False [-Y faces
    only; v6 lite: steps=[panel bottom z...], shade=1.0, style in FENCE_STYLES]); retaining_wall(length=8, height=1.2);
    utility_pole(height=11, transformer=<seeded>).
    """
    if kind not in _PROPS:
        raise ValueError(f'unknown prop {kind!r}; expected one of {PROP_KINDS}')
    mb = _MB(seed=seed * 17 + _sid(kind) % 997)
    h = _PROPS[kind](mb, int(seed), kw)
    me = mb.build(f'Prop|{kind}|s{seed}', PROP_KEYS + HOUSE_KEYS)
    me['height'] = float(h)
    me['kind'] = kind
    if 'length' in kw or kind in ('chainlink_fence', 'wood_fence', 'retaining_wall'):
        me['length'] = float(kw.get('length', {'chainlink_fence': 12.0, 'wood_fence': 12.0,
                                               'retaining_wall': 8.0}.get(kind, 0.0)))
    return me


# =============================================================================== previews
def _preview_ground(name, size, fn, res=120, color=(0.50, 0.41, 0.29)):
    xs = np.linspace(-size[0] / 2, size[0] / 2, res)
    ys = np.linspace(size[1], size[2], res)
    X, Y = np.meshgrid(xs, ys)
    Zg = fn(X, Y)
    verts = np.stack([X.ravel(), Y.ravel(), Zg.ravel()], 1)
    faces = []
    for j in range(res - 1):
        for i in range(res - 1):
            a = j * res + i
            faces.append((a, a + 1, a + res + 1, a + res))
    me = C.mesh_from_arrays(name, verts, faces, smooth=True)
    mat = bpy.data.materials.new(name + '_mat')
    mat.use_nodes = True
    nt = mat.node_tree
    bs = nt.nodes['Principled BSDF']
    noise = nt.nodes.new('ShaderNodeTexNoise')
    noise.inputs['Scale'].default_value = 0.08
    noise.inputs['Detail'].default_value = 6
    ramp = nt.nodes.new('ShaderNodeValToRGB')
    c0 = _lin(color) * 0.75
    c1 = _lin(color) * 1.15
    ramp.color_ramp.elements[0].color = (*c0, 1)
    ramp.color_ramp.elements[1].color = (*c1, 1)
    coord = nt.nodes.new('ShaderNodeTexCoord')
    nt.links.new(coord.outputs['Object'], noise.inputs['Vector'])
    nt.links.new(noise.outputs['Fac'], ramp.inputs['Fac'])
    nt.links.new(ramp.outputs['Color'], bs.inputs['Base Color'])
    bs.inputs['Roughness'].default_value = 0.95
    me.materials.append(mat)
    return C.object_from_mesh(name, me)


def _tree_mat():
    mat = bpy.data.materials.get('_preview_tree')
    if mat:
        return mat
    mat = bpy.data.materials.new('_preview_tree')
    mat.use_nodes = True
    nt = mat.node_tree
    bs = nt.nodes['Principled BSDF']
    noise = nt.nodes.new('ShaderNodeTexNoise')
    noise.inputs['Scale'].default_value = 1.5
    ramp = nt.nodes.new('ShaderNodeValToRGB')
    ramp.color_ramp.elements[0].color = (*_lin((0.10, 0.12, 0.06)), 1)
    ramp.color_ramp.elements[1].color = (*_lin((0.22, 0.24, 0.12)), 1)
    nt.links.new(noise.outputs['Fac'], ramp.inputs['Fac'])
    nt.links.new(ramp.outputs['Color'], bs.inputs['Base Color'])
    bs.inputs['Roughness'].default_value = 0.9
    bmp = nt.nodes.new('ShaderNodeBump')
    n2 = nt.nodes.new('ShaderNodeTexNoise')
    n2.inputs['Scale'].default_value = 6.0
    nt.links.new(n2.outputs['Fac'], bmp.inputs['Height'])
    nt.links.new(bmp.outputs['Normal'], bs.inputs['Normal'])
    return mat


def _tree_blob(name, loc, radius, rng):
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3, radius=radius, location=loc)
    ob = bpy.context.active_object
    ob.name = name
    ob.scale = (1.0, 1.0, rng.uniform(0.8, 1.15))
    me = ob.data
    co = np.array([v.co for v in me.vertices])
    disp = 1.0 + 0.16 * np.sin(co[:, 0] * 3.1 / radius + rng.random() * 6) * np.cos(co[:, 1] * 2.7 / radius) \
        + 0.10 * np.sin(co[:, 2] * 4.3 / radius + rng.random() * 6)
    co *= disp[:, None]
    for v, c in zip(me.vertices, co):
        v.co = c
    me.materials.append(_tree_mat())
    for p in me.polygons:
        p.use_smooth = True
    return ob


def _place(me, loc, rot=0.0):
    ob = C.object_from_mesh(me.name, me, location=loc, rotation_z=rot)
    return ob


def _seat_z(gf, me, x, y, rot):
    """Integrator rule: highest terrain under the rotated footprint + 0.05 m."""
    fx, fy = me['footprint']
    u, v = np.meshgrid(np.linspace(-fx / 2, fx / 2, 5), np.linspace(-fy / 2, fy / 2, 5))
    c, s_ = math.cos(rot), math.sin(rot)
    X = x + u * c - v * s_
    Y = y + u * s_ + v * c
    return float(np.max(gf(X, Y))) + 0.05


def preview(outdir, which=('a', 'b', 'c', 'd'), samples=48):
    from pathlib import Path
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    if 'c' in which:
        for i, st in enumerate(STYLES):
            C.reset_scene()
            C.setup_preview_world()
            house_materials()
            seed = [15, 12, 2, 4][i]
            me = make_house(st, seed, 'near', driveway=True)
            _place(me, (0, 0, 0))
            _preview_ground('ground', (120, -60, 80), lambda X, Y: np.minimum(0.0, 0.0 * X) - 0.05)
            print(st, 'near tris', C.triangle_count(me))
            fx, fy = me['footprint']
            dist = 15.0 + 0.5 * fy
            p = out / f'c_closeup_{st}.png'
            C.render_preview(p, camera_location=(-0.42 * dist, -dist, 1.7), target=(0.0, 0.0, 3.0 if 'story' in st else 2.5),
                             lens=26, samples=samples)
            paths.append(str(p))
    if 'a' in which:
        # a street of mixed near-LOD houses 50-90 m away on a gentle slope, eye-level 45 mm camera
        C.reset_scene()
        C.setup_preview_world()
        house_materials()
        rng = _rng(77)
        gf = lambda X, Y: 0.045 * np.clip(Y - 30.0, 0, None) + 0.012 * X + 0.6 * np.sin(X / 23.0)
        _preview_ground('ground', (300, -20, 240), gf, res=200)
        specs = [('mediterranean_2story', 15, -13, 52, 0.38), ('sided_2story', 12, 14, 60, -0.20),
                 ('mediterranean_1story', 4, -33, 72, 0.30), ('ranch_1story', 2, 31, 74, -0.35),
                 ('sided_2story', 22, -24, 94, 0.25), ('mediterranean_2story', 3, 1, 88, 0.10),
                 ('sided_2story', 8, 22, 95, -0.05), ('ranch_1story', 19, 44, 92, -0.25)]
        for st, sd, x, y, rot in specs:
            me = make_house(st, sd, 'near', driveway=True)
            _place(me, (x, y, _seat_z(gf, me, x, y, rot)), rot)
        for k in range(22):
            x = rng.uniform(-60, 60)
            y = rng.uniform(70, 115)
            _tree_blob(f'tree{k}', (x, y, float(gf(np.array(x), np.array(y))) + 4.0), rng.uniform(3.0, 5.0), rng)
        fz = float(gf(np.array(15.0), np.array(48.0)))
        _place(make_prop('chainlink_fence', 7, length=24.0, barbed=True), (4.0, 48.0, fz - 0.1))
        _place(make_prop('streetlight', 2), (20.0, 34.0, float(gf(np.array(20.0), np.array(34.0)))), math.pi)
        p = out / 'a_street.png'
        C.render_preview(p, camera_location=(0, 0, 1.6), target=(0, 60, 5.0), lens=38, samples=samples)
        paths.append(str(p))
    if 'b' in which:
        C.reset_scene()
        C.setup_preview_world()
        house_materials()
        rng = _rng(88)
        gf = lambda X, Y: 0.20 * np.clip(Y - 150.0, 0, None) + 0.015 * X + 2.0 * np.sin(X / 40.0)
        _preview_ground('ground', (1000, -20, 1000), gf, res=220)
        n = 0
        cache = {}
        for row, y in enumerate(np.arange(200, 640, 34)):
            for x in np.arange(-300, 300, 21) + (row % 2) * 10:
                if rng.random() < 0.18:
                    continue
                yy = y + rng.uniform(-3, 3)
                xx = x + rng.uniform(-3, 3)
                st = str(rng.choice(STYLES, p=[0.3, 0.32, 0.23, 0.15]))
                sd = int(rng.integers(0, 12))
                lod = 'mid' if yy < 380 else 'far'
                key = (st, sd, lod)
                if key not in cache:
                    cache[key] = make_house(st, sd, lod)
                rot = rng.uniform(-0.15, 0.15)
                _place(cache[key], (xx, yy, _seat_z(gf, cache[key], xx, yy, rot)), rot)
                n += 1
                for t in range(rng.integers(1, 3)):
                    tx = xx + rng.uniform(-12, 12)
                    ty = yy + rng.uniform(-22, -8)
                    _tree_blob(f'tr{n}_{t}', (tx, ty, float(gf(np.array(tx), np.array(ty))) + 3.5), rng.uniform(3.5, 6.0), rng)
        print('hillside houses', n)
        p = out / 'b_hillside.png'
        C.render_preview(p, camera_location=(0, 0, 1.6), target=(40, 400, 52), lens=68, samples=samples)
        paths.append(str(p))
    if 'd' in which:
        C.reset_scene()
        C.setup_preview_world()
        _preview_ground('ground', (80, -10, 60), lambda X, Y: 0.0 * X - 0.02)
        _place(make_prop('streetlight', 1), (4.0, 15.0, 0.0), math.pi)
        _place(make_prop('chainlink_fence', 2, length=9.0, barbed=True), (-9.0, 12.0, 0.0))
        _place(make_prop('wood_fence', 3, length=8.0), (-4.0, 20.0, 0.0))
        _place(make_prop('retaining_wall', 4, length=6.0, height=1.0), (5.5, 11.0, 0.0))
        _place(make_prop('utility_pole', 5, transformer=True), (-6.0, 22.0, 0.0))
        p = out / 'd_props.png'
        C.render_preview(p, camera_location=(0, 0, 1.6), target=(-0.5, 15, 3.6), lens=22, samples=samples)
        paths.append(str(p))
    return paths


def _main():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    if '--preview' in argv:
        outdir = argv[argv.index('--preview') + 1]
        which = ('a', 'b', 'c', 'd')
        if '--only' in argv:
            which = tuple(argv[argv.index('--only') + 1].split(','))
        samples = int(argv[argv.index('--samples') + 1]) if '--samples' in argv else 48
        if '--retex' in argv:
            ensure_textures(force=True)
        for p in preview(outdir, which, samples):
            print('PREVIEW', p)


if __name__ == '__main__':
    _main()
