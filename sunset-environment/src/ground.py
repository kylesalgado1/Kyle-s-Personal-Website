"""Ground surfaces and scatterable ground cover for the lavender-sunset environment.

Everything here is procedural and seeded: tiling PBR textures are painted with
numpy (a z-buffered stroke / pebble rasteriser with baked cavity shading), the
plant cards come from one painted RGBA atlas, rocks and pebbles are scripted
low-poly meshes.

Integrator API (see ``__doc__`` of each function):

    TILE_M                     tile size in metres per material key; UV = world_xy / TILE_M[key]
    build_ground_materials()   -> {'dirt','dry_grass','asphalt','concrete','rock','cover'}: Material
    COVER_KINDS                kind -> {'variants','height_range','habitat','density_per_m2',...}
    build_cover_library(seed)  -> {(kind, variant): Mesh}  named 'Cover|{kind}|v{variant}'
    macro_tint(key, x, y)      -> (N, 4) RGBA multipliers to paint into the 'tint' attribute
    prepare_ground_mesh(me, key, matrix_world=None)  writes world UVs + macro 'tint'

Cover meshes ship a NON-white 'tint' (base darkening 0.55-0.7 -> 1, per-card / per-stone
colour variation): MULTIPLY instance colours onto it, never overwrite it. Plant cards bake
their front faces toward -Y (the main camera): keep random Z rotation within
COVER_KINDS[kind]['max_rotation_deg'] and do not mirror instances.

Lighting: at strength 1 the dusk sky renders this ground crimson and ~3x too dark (PBR Neutral's
toe saturates dark values). PHOTO_MATCH_LIGHT is the world strength + sky-colour gain with which the
lot and asphalt match the photo; apply_preview_light() applies it, --photo-light renders with it.

Previews scatter cover with COVER_KINDS densities and placement.ground_cover's distance thinning,
yaw and scale rules, so the COVER matches what the scene ships (field cover ends at y = 46 m). The
preview GROUND does not: it carries macro_tint(), while the shipped terrain carries layout.py's
macro_albedo / texture mean, which is ~1.9x brighter and greyer than macro_tint('dry_grass').

Standalone:  Blender -b --factory-startup --python ground.py -- --preview <outdir> [--photo-light] [--force]
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import bpy

_SRC = str(Path(__file__).resolve().parent)   # this folder (no absolute path: copies stay self-contained)
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
import common as C  # noqa: E402

TEX_VERSION = 18          # bump to force texture regeneration for everybody (18: v4 mid-scale contrast)
TILE_M = {'dirt': 3.0, 'dry_grass': 4.0, 'asphalt': 4.0, 'concrete': 2.0, 'rock': 1.0}
TEX_RES = {'dirt': 2048, 'dry_grass': 2048, 'asphalt': 2048, 'concrete': 2048, 'rock': 1024}
ATLAS_RES = 2048
ATLAS_NAME = 'ground_cover_atlas.png'
_STAMP = 'ground_textures.json'
GRASS_SPECULAR_LEVEL = 0.2   # Principled 'Specular IOR Level' for dry grass (0.5 = default)

# Shared linear-albedo palette (textures and atlas use the same constants).
STRAW = np.array([           # v3: ~13% more red; the photo's straw is a saturated orange-gold
    [0.52, 0.265, 0.095], # golden straw
    [0.50, 0.275, 0.12],  # pale straw
    [0.36, 0.225, 0.125], # weathered grey straw
    [0.25, 0.123, 0.055], # old brown thatch
    [0.58, 0.34, 0.155],  # bleached
], np.float32)
STRAW_W = np.array([0.30, 0.25, 0.25, 0.12, 0.08])
SOIL = np.array([0.158, 0.085, 0.042], np.float32)
GREEN = np.array([[0.075, 0.105, 0.050], [0.095, 0.120, 0.068], [0.060, 0.085, 0.045]], np.float32)


# =============================================================================
#                                small numpy kit
# =============================================================================
def _smooth(e0, e1, x):
    t = np.clip((np.asarray(x, np.float64) - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _norm(a):
    a = np.asarray(a, np.float64)
    return (a - a.mean()) / (a.std() + 1e-12)


def _aniso_blur(img, sa, sb, theta):
    """Periodic anisotropic Gaussian blur (sigma sa along angle theta, sb across)."""
    h, w = img.shape
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    fa = fx * math.cos(theta) + fy * math.sin(theta)
    fb = -fx * math.sin(theta) + fy * math.cos(theta)
    k = np.exp(-2 * math.pi ** 2 * (sa ** 2 * fa ** 2 + sb ** 2 * fb ** 2))
    return np.real(np.fft.ifft2(np.fft.fft2(img) * k))


def _hash01(ix, iy, seed=0):
    h = (np.asarray(ix, np.int64) * 374761393 + np.asarray(iy, np.int64) * 668265263 + seed * 1442695041) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((h ^ (h >> 16)) & 0xFFFFFF).astype(np.float64) / float(0xFFFFFF)


def _vnoise(x, y, seed=0):
    x = np.asarray(x, np.float64); y = np.asarray(y, np.float64)
    ix = np.floor(x).astype(np.int64); iy = np.floor(y).astype(np.int64)
    fx = x - ix; fy = y - iy
    sx = fx * fx * (3 - 2 * fx); sy = fy * fy * (3 - 2 * fy)
    a = _hash01(ix, iy, seed); b = _hash01(ix + 1, iy, seed)
    c = _hash01(ix, iy + 1, seed); d = _hash01(ix + 1, iy + 1, seed)
    top = a + (b - a) * sx; bot = c + (d - c) * sx
    return top + (bot - top) * sy


def _fbm2(x, y, octaves=4, seed=0):
    """Non-periodic value-noise fBm in -1..1 for world-space points."""
    x = np.asarray(x, np.float64); y = np.asarray(y, np.float64)
    tot = np.zeros(np.broadcast(x, y).shape); amp = 1.0; norm = 0.0
    for o in range(octaves):
        tot += amp * (_vnoise(x, y, seed + 31 * o) * 2 - 1)
        norm += amp; amp *= 0.5
        x, y = (x * 0.8 - y * 0.6) * 2.03, (x * 0.6 + y * 0.8) * 2.03
    return tot / norm


def _worley(n, cells, seed):
    """Tileable Worley noise: F1, F2 (in cell units) and nearest-cell id."""
    rng = np.random.default_rng(seed)
    pts = rng.random((cells, cells, 2)).astype(np.float32)
    cs = n / cells
    g = (np.arange(n, dtype=np.float32) + 0.5) / cs
    cxi = np.floor(g).astype(np.int64); fxs = g - cxi
    CX = np.broadcast_to(cxi[None, :], (n, n)); CY = np.broadcast_to(cxi[:, None], (n, n))
    FX = np.broadcast_to(fxs[None, :], (n, n)); FY = np.broadcast_to(fxs[:, None], (n, n))
    F1 = np.full((n, n), 9.0, np.float32); F2 = np.full((n, n), 9.0, np.float32)
    ID = np.zeros((n, n), np.int64)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            nx = (CX + dx) % cells; ny = (CY + dy) % cells
            p = pts[ny, nx]
            d = np.sqrt((dx + p[..., 0] - FX) ** 2 + (dy + p[..., 1] - FY) ** 2)
            closer = d < F1
            F2 = np.where(closer, F1, np.minimum(F2, d))
            ID = np.where(closer, ny * cells + nx, ID)
            F1 = np.where(closer, d, F1)
    return F1, F2, ID


# =============================================================================
#                       z-buffered splat rasteriser
# =============================================================================
class _ZBuf:
    """Flat z-buffer + colour canvas. Samples with the highest z win per pixel."""

    def __init__(self, w, h, ch=3, wrap=True, z0=None, col0=None):
        self.w, self.h, self.wrap = w, h, wrap
        self.z = np.full(w * h, -1e9, np.float32) if z0 is None else np.asarray(z0, np.float32).ravel().copy()
        self.col = (np.zeros((w * h, ch), np.float32) if col0 is None
                    else np.asarray(col0, np.float32).reshape(w * h, ch).copy())

    def index(self, x, y):
        ix = np.floor(x).astype(np.int64); iy = np.floor(y).astype(np.int64)
        if self.wrap:
            return (iy % self.h) * self.w + (ix % self.w), None
        ok = (ix >= 0) & (ix < self.w) & (iy >= 0) & (iy < self.h)
        return np.where(ok, iy * self.w + ix, 0), ok

    def lookup(self, flat, x, y):
        idx, _ = self.index(x, y)
        return flat[idx]

    def put(self, x, y, z, col):
        idx, ok = self.index(x, y)
        z = np.asarray(z, np.float32)
        if ok is not None:
            idx, z, col = idx[ok], z[ok], col[ok]
        if len(idx) == 0:
            return
        order = np.lexsort((z, idx))
        s = idx[order]
        last = np.ones(len(s), bool); last[:-1] = s[1:] != s[:-1]
        win = order[last]
        wi = idx[win]
        better = z[win] > self.z[wi]
        win = win[better]; wi = wi[better]
        self.z[wi] = z[win]
        self.col[wi] = col[win]


def _expand(cx, cy, tx, ty, w, step=0.5):
    """Spread centre-line samples across the stroke width. Returns px, py, s(-1..1), k(centre index)."""
    pxs, pys, ss, ks = [], [], [], []
    lo = -1.0
    for hi in (1.5, 3.0, 6.0, 12.0, 24.0, 48.0, 96.0, 1e9):
        sel = np.nonzero((w > lo) & (w <= hi))[0]
        if len(sel):
            top = min(hi, float(w[sel].max()))
            S = int(math.ceil(top / step)) + 2
            s = np.linspace(-1, 1, S, dtype=np.float32)
            half = (w[sel] * 0.5)[:, None] * s[None, :]
            pxs.append((cx[sel, None] - ty[sel, None] * half).ravel())
            pys.append((cy[sel, None] + tx[sel, None] * half).ravel())
            ss.append(np.broadcast_to(s, (len(sel), S)).ravel())
            ks.append(np.repeat(sel, S))
        lo = hi
    if not pxs:
        e = np.zeros(0)
        return e, e, e, np.zeros(0, np.int64)
    return np.concatenate(pxs), np.concatenate(pys), np.concatenate(ss), np.concatenate(ks)


def _draw_arcs(zb, x0, y0, ang, L, curv, width_fn, z_fn, col_fn, step=0.5, chunk=900):
    """Rasterise many circular-arc strokes (pixel units) into ``zb``.

    width_fn(sid, t) -> width px; z_fn(sid, t, s, px, py) -> z; col_fn(...) -> (n, ch).
    """
    N = len(x0)
    if N == 0:
        return
    order = np.argsort(L, kind='stable')
    for c in np.array_split(order, max(1, int(math.ceil(N / chunk)))):
        if len(c) == 0:
            continue
        T = int(math.ceil(L[c].max() / step)) + 1
        t = ((np.arange(T) + 0.5) / T).astype(np.float32)
        th = ang[c, None] + curv[c, None] * (t[None, :] - 0.5)
        dl = (L[c] / T)[:, None]
        ct, st = np.cos(th), np.sin(th)
        dx, dy = ct * dl, st * dl
        cx = x0[c, None] + np.cumsum(dx, 1) - 0.5 * dx
        cy = y0[c, None] + np.cumsum(dy, 1) - 0.5 * dy
        sid = np.repeat(c, T); tt = np.tile(t, len(c))
        w = np.asarray(width_fn(sid, tt), np.float32)
        px, py, s, k = _expand(cx.ravel(), cy.ravel(), ct.ravel(), st.ravel(), w, step)
        sk, tk = sid[k], tt[k]
        zb.put(px, py, z_fn(sk, tk, s, px, py), col_fn(sk, tk, s, px, py))


def _draw_blobs(zb, x, y, r, z_fn, col_fn, step=0.5, chunk=3000):
    """Rasterise round-ish blobs. z_fn(bid, u, v, px, py) returns -inf outside the blob."""
    N = len(x)
    if N == 0:
        return
    order = np.argsort(r, kind='stable')
    for c in np.array_split(order, max(1, int(math.ceil(N / chunk)))):
        if len(c) == 0:
            continue
        rmax = float(r[c].max())
        G = int(math.ceil(2 * rmax / step)) + 2
        o = np.linspace(-1, 1, G, dtype=np.float32)
        U = np.broadcast_to(o[None, None, :], (len(c), G, G)).ravel()
        V = np.broadcast_to(o[None, :, None], (len(c), G, G)).ravel()
        bid = np.repeat(c, G * G)
        px = x[bid] + U * r[bid]; py = y[bid] + V * r[bid]
        z = z_fn(bid, U, V, px, py)
        keep = np.isfinite(z)
        if keep.any():
            zb.put(px[keep], py[keep], z[keep], col_fn(bid[keep], U[keep], V[keep], px[keep], py[keep]))


def _resample_poly(P, step):
    seg = np.diff(P, axis=0)
    sl = np.hypot(seg[:, 0], seg[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(sl)])
    total = max(cum[-1], 1e-6)
    n = max(2, int(total / step) + 2)
    d = np.linspace(0, total, n)
    x = np.interp(d, cum, P[:, 0]); y = np.interp(d, cum, P[:, 1])
    gx = np.gradient(x); gy = np.gradient(y)
    gl = np.hypot(gx, gy) + 1e-9
    return x, y, gx / gl, gy / gl, d / total


def _finish_texture(name, zb, n, px_m, ao, normal_gain, blur_col=0.55, col_post=None, h_post=None):
    """Bake cavity shading into the albedo, write basecolor + normal PNGs, return stats."""
    H = zb.z.reshape(n, n).astype(np.float64)
    if h_post is not None:
        H = h_post(H)
    col = zb.col.reshape(n, n, 3).astype(np.float64)
    occ = np.ones((n, n))
    for sig, k in ao:
        d = C.gaussian_blur_wrap(H, sig) - H
        occ *= np.exp(-np.clip(d, 0, None) * k)
    col = col * occ[..., None]
    if col_post is not None:
        col = col_post(col, H)
    if blur_col:
        col = C.gaussian_blur_wrap(col, blur_col)
    nrm = C.height_to_normal(C.gaussian_blur_wrap(H, 0.7), strength=normal_gain / px_m)
    C.save_image(f'ground_{name}_basecolor.png', C.linear_to_srgb(np.clip(col, 0, 1)))
    C.save_image(f'ground_{name}_normal.png', nrm)
    lum = col @ np.array([0.2126, 0.7152, 0.0722])
    big = C.gaussian_blur_wrap(lum, n / 8)
    return {'mean_lin': [round(float(v), 4) for v in col.reshape(-1, 3).mean(0)],
            'lum': round(float(lum.mean()), 4), 'lum_p5_p95': [round(float(v), 4) for v in np.percentile(lum, [5, 95])],
            'tile_eighth_std_rel': round(float(big.std() / lum.mean()), 4)}


# =============================================================================
#                             tiling textures
# =============================================================================
def _straw_layer(zb, rng, n, count, Lpx, Wpx, ang, soil_flat, lift, arch, thick, palette_w=None,
                 x=None, y=None, palette=STRAW, bright=None, curv_sd=0.35):
    """Matted straw fragments: thin, slightly arched, colour-varied strokes."""
    if x is None:
        x = rng.uniform(0, n, count); y = rng.uniform(0, n, count)
    count = len(x)
    pal_i = rng.choice(len(palette), count, p=(palette_w if palette_w is not None else STRAW_W))
    base = palette[pal_i] * (rng.uniform(0.75, 1.18, count) if bright is None else bright)[:, None]
    base = base * (1 + rng.normal(0, 0.035, (count, 3)))
    curv = rng.normal(0, curv_sd, count)
    ph = rng.uniform(0, 6.28, count)
    broken = rng.random(count) < 0.6     # cut fragments keep their width to the end

    def wfn(sid, t):
        tip = np.where(broken[sid], 1.0, np.clip((1 - t ** 2.5), 0.15, 1))
        return Wpx[sid] * tip * (0.85 + 0.15 * np.sin(t * 9 + ph[sid]))

    def zfn(sid, t, s, px, py):
        return (zb.lookup(soil_flat, px, py) + lift[sid] + arch[sid] * np.sin(np.pi * t)
                + thick[sid] * np.sqrt(np.clip(1 - s * s, 0, 1)))

    def cfn(sid, t, s, px, py):
        c = base[sid] * (1 - 0.22 * s[:, None] ** 2)
        c *= (1 + 0.06 * np.sin(t * Lpx[sid] * 0.5 + ph[sid]))[:, None]
        c *= (0.9 + 0.14 * t)[:, None]
        return c.astype(np.float32)

    _draw_arcs(zb, x, y, ang, Lpx, curv, wfn, zfn, cfn)


def _density_points(rng, n, count, dens):
    """Rejection-sample ``count`` points with acceptance probability ``dens`` (n x n, 0..1)."""
    xs, ys = [], []
    got = 0
    while got < count:
        m = int((count - got) * 2.5 / max(dens.mean(), 0.05)) + 100
        x = rng.uniform(0, n, m); y = rng.uniform(0, n, m)
        a = dens[y.astype(int) % n, x.astype(int) % n]
        k = rng.random(m) < a
        xs.append(x[k]); ys.append(y[k]); got += int(k.sum())
    return np.concatenate(xs)[:count], np.concatenate(ys)[:count]


def _pebbles(zb, rng, count, rlo, rhi, soil_flat, colors, weights, sink=(0.1, 0.5), x=None, y=None,
             hfac=0.55, px_m=1e-3, irregular=0.18):
    n = zb.w
    if x is None:
        x = rng.uniform(0, n, count); y = rng.uniform(0, n, count)
    count = len(x)
    r = np.exp(rng.uniform(np.log(rlo), np.log(rhi), count))
    asp = rng.uniform(0.55, 1.0, count); rot = rng.uniform(0, np.pi, count)
    h = r * px_m * hfac * rng.uniform(0.6, 1.2, count)
    sk = rng.uniform(*sink, count) * h
    ci = rng.choice(len(colors), count, p=weights)
    col = colors[ci] * rng.uniform(0.8, 1.15, count)[:, None]
    p1, p2 = rng.uniform(0, 6.28, count), rng.uniform(0, 6.28, count)
    a3 = rng.uniform(0.3, 1.0, count) * irregular

    def zfn(b, U, V, px, py):
        cr, sr = np.cos(rot[b]), np.sin(rot[b])
        u = (U * cr + V * sr); v = (-U * sr + V * cr) / asp[b]
        rho = np.sqrt(u * u + v * v); phi = np.arctan2(v, u)
        m = 1 + a3[b] * np.cos(3 * phi + p1[b]) + 0.5 * a3[b] * np.cos(5 * phi + p2[b])
        q = rho / m
        dome = np.sqrt(np.clip(1 - q * q, 0, 1)) ** 0.8
        z = zb.lookup(soil_flat, px, py) + h[b] * dome - sk[b]
        return np.where(q < 1, z, -np.inf).astype(np.float32)

    def cfn(b, U, V, px, py):
        rho = np.sqrt(U * U + V * V)
        sh = (1.04 - 0.25 * rho ** 2 + 0.08 * (V - U) * 0.5)
        speck = 1 + 0.10 * (_hash01((px * 1.7).astype(int), (py * 1.7).astype(int), 7) - 0.5)
        return (col[b] * (sh * speck)[:, None]).astype(np.float32)

    _draw_blobs(zb, x, y, r, zfn, cfn)


def tex_dirt(seed=101):
    """Vacant-lot soil: compacted brown soil, decomposed granite, pebbles, twigs, leaves, matted straw."""
    n = TEX_RES['dirt']; px_m = TILE_M['dirt'] / n
    rng = np.random.default_rng(seed)
    lump = C.fbm_tileable((n, n), octaves=7, base_freq=12, persistence=0.55, seed=seed + 1)
    macro = _norm(C.fbm_tileable((n, n), octaves=4, base_freq=12, persistence=0.5, seed=seed + 2))
    hue = _norm(C.fbm_tileable((n, n), octaves=4, base_freq=8, persistence=0.6, seed=seed + 3))
    grain = C.gaussian_blur_wrap(rng.random((n, n)), 0.8)
    # elongated scuff / compaction patches in two directions
    sc = (_norm(_aniso_blur(rng.standard_normal((n, n)), 34, 9, 0.4)) +
          _norm(_aniso_blur(rng.standard_normal((n, n)), 30, 8, 2.2)))
    scuff = _smooth(1.5, 2.8, sc)
    # polygonal drying cracks (visible only where the soil is bare)
    F1, F2, _ = _worley(n, 22, seed + 4)
    crack = np.exp(-((F2 - F1) / 0.035) ** 2)
    soil_h = (0.0045 * (lump - 0.5) * 2 + 0.0007 * (grain - 0.5) * 2 - 0.0012 * scuff
              - 0.0015 * crack * (0.3 + 0.7 * scuff))
    red = SOIL * np.array([1.08, 0.94, 0.86]); grey = SOIL * np.array([0.92, 1.0, 1.12])
    hm = _smooth(-1.2, 1.2, hue)[..., None]
    soil_c = red * hm + grey * (1 - hm)
    soil_c = soil_c * (0.86 + 0.28 * lump[..., None]) * (0.93 + 0.14 * grain[..., None])
    comp = SOIL * np.array([1.25, 1.22, 1.25])
    soil_c = soil_c * (1 - 0.45 * scuff[..., None]) + comp * 0.45 * scuff[..., None]
    soil_c *= (1 - 0.35 * crack * (0.3 + 0.7 * scuff))[..., None]
    # the soil seen between the straw in the photo is a dull grey-brown, not terracotta
    soil_y = (soil_c @ np.array([0.2126, 0.7152, 0.0722]))[..., None]
    soil_c = 1.12 * (soil_c * 0.7 + soil_y * np.array([1.12, 0.98, 0.86]) * 0.3)   # pale, dusty
    zb = _ZBuf(n, n, 3, True, soil_h, soil_c)
    soil_flat = soil_h.ravel().astype(np.float32)

    # decomposed granite grains
    grain_cols = np.array([[0.25, 0.21, 0.17], [0.27, 0.19, 0.14], [0.33, 0.31, 0.29],
                           [0.08, 0.07, 0.06], [0.20, 0.155, 0.11]], np.float32)
    _pebbles(zb, rng, 70000, 0.6, 1.5, soil_flat, grain_cols, [0.35, 0.18, 0.07, 0.2, 0.2],
             sink=(0.0, 0.4), px_m=px_m, hfac=0.6, irregular=0.1)
    # pebbles 3-15 mm and a few 2-4 cm stones
    peb_cols = np.array([[0.22, 0.20, 0.18], [0.27, 0.22, 0.16], [0.24, 0.15, 0.10],
                         [0.36, 0.34, 0.31], [0.10, 0.09, 0.085], [0.19, 0.18, 0.16]], np.float32)
    pw = [0.25, 0.22, 0.13, 0.12, 0.1, 0.18]
    _pebbles(zb, rng, 2600, 1.8, 6.5, soil_flat, peb_cols, pw, sink=(0.15, 0.55), px_m=px_m)
    _pebbles(zb, rng, 90, 7.0, 15.0, soil_flat, peb_cols, pw, sink=(0.25, 0.6), px_m=px_m, irregular=0.22)

    # twigs (with a few side branches)
    nt = 230
    tx0 = rng.uniform(0, n, nt); ty0 = rng.uniform(0, n, nt)
    tL = np.exp(rng.uniform(np.log(25), np.log(130), nt)); tW = rng.uniform(1.6, 3.6, nt)
    tang = rng.uniform(0, 2 * np.pi, nt); tcurv = rng.normal(0, 0.5, nt)
    tcol = np.array([[0.13, 0.10, 0.07], [0.20, 0.155, 0.11], [0.25, 0.22, 0.18], [0.09, 0.07, 0.05]], np.float32)
    tci = tcol[rng.integers(0, 4, nt)] * rng.uniform(0.85, 1.15, nt)[:, None]
    tlift = rng.uniform(0.0005, 0.006, nt).astype(np.float32); tthk = (tW * px_m * 0.5).astype(np.float32)
    tph = rng.uniform(0, 6.28, nt)
    _draw_arcs(zb, tx0, ty0, tang, tL, tcurv,
               lambda sid, t: tW[sid] * (1 - 0.35 * t),
               lambda sid, t, s, px, py: (zb.lookup(soil_flat, px, py) + tlift[sid]
                                          + tthk[sid] * np.sqrt(np.clip(1 - s * s, 0, 1))),
               lambda sid, t, s, px, py: (tci[sid] * (1 - 0.35 * s[:, None] ** 2)
                                          * (1 + 0.1 * np.sin(t * tL[sid] * 0.8 + tph[sid]))[:, None]).astype(np.float32))

    # leaf litter (eucalyptus strips, oak leaves) with curled edges
    nl = 240
    lx = rng.uniform(0, n, nl); ly = rng.uniform(0, n, nl)
    euc = rng.random(nl) < 0.55
    lL = np.where(euc, rng.uniform(55, 100, nl), rng.uniform(26, 50, nl))
    lW = np.where(euc, rng.uniform(7, 11, nl), rng.uniform(12, 20, nl))
    lang = rng.uniform(0, 2 * np.pi, nl); lcurv = np.where(euc, rng.normal(0, 0.6, nl), rng.normal(0, 0.15, nl))
    lcol = np.array([[0.20, 0.12, 0.06], [0.17, 0.12, 0.08], [0.26, 0.20, 0.14], [0.10, 0.07, 0.045],
                     [0.24, 0.15, 0.08]], np.float32)
    lci = lcol[rng.integers(0, 5, nl)] * rng.uniform(0.85, 1.15, nl)[:, None]
    llift = rng.uniform(0.0003, 0.004, nl).astype(np.float32); lcurl = rng.uniform(0.0005, 0.0025, nl).astype(np.float32)
    lob = rng.uniform(0, 6.28, nl)

    def leaf_w(sid, t):
        base = lW[sid] * np.sin(np.pi * np.clip(t, 0, 1)) ** 0.75
        return np.where(euc[sid], base, base * (0.8 + 0.2 * np.abs(np.sin(t * 14 + lob[sid]))))

    _draw_arcs(zb, lx, ly, lang, lL, lcurv, leaf_w,
               lambda sid, t, s, px, py: (zb.lookup(soil_flat, px, py) + llift[sid] + lcurl[sid] * s * s
                                          + 0.0015 * np.sin(np.pi * t)),
               lambda sid, t, s, px, py: (lci[sid] * np.where(np.abs(s) < 0.1, 0.78, 1.0)[:, None]
                                          * (0.92 + 0.12 * np.abs(s))[:, None]).astype(np.float32))

    # matted dead grass: the dominant cover in the photo's lot
    # straw density: 25 cm patches x 5-10 cm matted clumps / gaps (the clump scale is what keeps
    # straw-vs-soil contrast alive at 3-10 m, after mip-mapping), thinned on scuffed paths
    clumps = _norm(C.fbm_tileable((n, n), octaves=3, base_freq=36, persistence=0.5, seed=seed + 8))
    # v3: the photo's lot is almost fully thatched with pale golden straw (little bare soil)
    dens = (0.70 + 0.30 * _smooth(-1.5, 1.2, macro)) * (0.48 + 0.52 * _smooth(-1.1, 0.9, clumps))
    dens = dens * (1 - 0.40 * scuff)
    flow = 2.0 * C.fbm_tileable((n, n), octaves=3, base_freq=4, seed=seed + 7) * np.pi * 2
    lot_w = np.array([0.22, 0.30, 0.18, 0.06, 0.24])     # pale / bleached / golden straw over the lot
    # long intact blades first (they lie underneath), then the bulk of short broken pieces
    nlb = 2500
    lx_, ly_ = _density_points(rng, n, nlb, dens)
    lbL = rng.uniform(70, 200, nlb); lbW = rng.uniform(2.4, 4.2, nlb)
    _straw_layer(zb, rng, n, nlb, lbL, lbW, flow[ly_.astype(int) % n, lx_.astype(int) % n] + rng.normal(0, 1.2, nlb),
                 soil_flat, rng.uniform(0.0003, 0.004, nlb).astype(np.float32), rng.uniform(0, 0.004, nlb).astype(np.float32),
                 (lbW * px_m * 0.3).astype(np.float32), x=lx_, y=ly_, palette_w=lot_w, curv_sd=0.6,
                 bright=rng.uniform(0.92, 1.28, nlb))
    ns = 54000
    sx, sy = _density_points(rng, n, ns, dens)
    sL = np.clip(np.exp(rng.normal(np.log(25), 0.5, ns)), 8, 110)
    sW = rng.uniform(2.0, 4.4, ns)
    sang = flow[sy.astype(int) % n, sx.astype(int) % n] + rng.normal(0, 1.4, ns)
    lift = rng.uniform(0.0003, 0.009, ns).astype(np.float32)
    arch = rng.uniform(0, 0.0025, ns).astype(np.float32)
    thick = (sW * px_m * 0.3).astype(np.float32)
    _straw_layer(zb, rng, n, ns, sL, sW, sang, soil_flat, lift, arch, thick, x=sx, y=sy, palette_w=lot_w,
                 curv_sd=1.1, bright=rng.uniform(0.90, 1.28, len(sx)))
    # chaff: tiny fragments everywhere
    nc = 22000
    cx_, cy_ = _density_points(rng, n, nc, 0.3 + 0.7 * dens)
    cL = rng.uniform(4, 12, nc); cW = rng.uniform(1.4, 2.6, nc)
    _straw_layer(zb, rng, n, nc, cL, cW, rng.uniform(0, 6.3, nc), soil_flat,
                 rng.uniform(0.0002, 0.004, nc).astype(np.float32), np.zeros(nc, np.float32),
                 (cW * px_m * 0.4).astype(np.float32), x=cx_, y=cy_, bright=rng.uniform(0.75, 1.05, nc))
    return _finish_texture('dirt', zb, n, px_m, ao=[(1.2, 330.0), (4.0, 110.0), (14.0, 30.0)], normal_gain=0.5)


def tex_dry_grass(seed=202):
    """Californian summer annual grassland seen from above: tussocks, lodged straw, seed heads."""
    n = TEX_RES['dry_grass']; px_m = TILE_M['dry_grass'] / n
    rng = np.random.default_rng(seed)
    lump = C.fbm_tileable((n, n), octaves=6, base_freq=10, persistence=0.55, seed=seed + 1)
    macro = _norm(C.fbm_tileable((n, n), octaves=4, base_freq=14, persistence=0.5, seed=seed + 2))
    bare = _smooth(1.6, 2.6, macro)
    soil_h = 0.008 * (lump - 0.5) * 2
    soil_c = SOIL * np.array([1.45, 1.4, 1.35]) * (0.85 + 0.3 * lump[..., None])
    zb = _ZBuf(n, n, 3, True, soil_h, soil_c)
    soil_flat = soil_h.ravel().astype(np.float32)
    _pebbles(zb, rng, 20000, 0.6, 1.5, soil_flat,
             np.array([[0.28, 0.24, 0.19], [0.08, 0.07, 0.06], [0.40, 0.38, 0.35]], np.float32),
             [0.6, 0.25, 0.15], sink=(0.0, 0.4), px_m=px_m)
    flow = (C.fbm_tileable((n, n), octaves=3, base_freq=8, seed=seed + 5) * 2.5 * np.pi * 2)
    # lodged / matted layer
    nm = 30000
    mx, my = _density_points(rng, n, nm, 0.25 + 0.75 * (1 - bare))
    mL = np.clip(np.exp(rng.normal(np.log(55), 0.5, nm)), 14, 200); mW = rng.uniform(1.5, 2.8, nm)
    mang = flow[my.astype(int) % n, mx.astype(int) % n] + rng.normal(0, 0.9, nm)
    _straw_layer(zb, rng, n, nm, mL, mW, mang, soil_flat,
                 rng.uniform(0.001, 0.02, nm).astype(np.float32), rng.uniform(0, 0.004, nm).astype(np.float32),
                 (mW * px_m * 0.45).astype(np.float32), x=mx, y=my, bright=rng.uniform(1.0, 1.38, nm))
    # standing tussocks seen from above: radial bursts, high centre
    ntu = 900
    tx, ty = _density_points(rng, n, ntu, np.clip(1 - 1.2 * bare, 0.02, 1))
    per = rng.integers(12, 26, ntu)
    cid = np.repeat(np.arange(ntu), per); nb = len(cid)
    zc = rng.uniform(0.03, 0.12, ntu)
    dirb = flow[ty.astype(int) % n, tx.astype(int) % n] + rng.normal(0, 0.5, ntu)
    lean = rng.uniform(0.3, 0.8, ntu)
    a = rng.uniform(0, 2 * np.pi, nb)
    a = np.angle((1 - lean[cid]) * np.exp(1j * a) + lean[cid] * np.exp(1j * dirb[cid])) + rng.normal(0, 0.25, nb)
    bL = np.clip(np.exp(rng.normal(np.log(75), 0.45, nb)), 20, 200); bW = rng.uniform(1.5, 2.8, nb)
    off = rng.uniform(0, 12, nb)
    oa = rng.uniform(0, 2 * np.pi, nb)
    bx = tx[cid] + off * np.cos(oa); by = ty[cid] + off * np.sin(oa)
    pal_i = rng.choice(len(STRAW), nb, p=STRAW_W)
    bcol = (STRAW[pal_i] * rng.uniform(1.06, 1.38, nb)[:, None]).astype(np.float32)
    bph = rng.uniform(0, 6.28, nb); bcurv = rng.normal(0, 0.4, nb)
    zcb = zc[cid].astype(np.float32)
    _draw_arcs(zb, bx, by, a, bL, bcurv,
               lambda sid, t: bW[sid] * np.clip(1 - t ** 3, 0.2, 1),
               lambda sid, t, s, px, py: (zcb[sid] * (1 - 0.75 * t) + 0.001 * np.sqrt(np.clip(1 - s * s, 0, 1))),
               lambda sid, t, s, px, py: (bcol[sid] * (1 - 0.22 * s[:, None] ** 2)
                                          * (0.88 + 0.22 * t)[:, None]
                                          * (1 + 0.05 * np.sin(t * bL[sid] * 0.5 + bph[sid]))[:, None]).astype(np.float32))
    # seed heads at some blade tips (oat spikelets / brome / foxtail clusters)
    tips = rng.random(nb) < 0.22
    ti = np.nonzero(tips)[0]
    # approximate tip position of an arc: chord of length L*sinc(curv/2)
    chord = bL[ti] * np.sinc(bcurv[ti] / (2 * np.pi))
    tipx = bx[ti] + chord * np.cos(a[ti]); tipy = by[ti] + chord * np.sin(a[ti])
    k = rng.integers(2, 5, len(ti)); hid = np.repeat(np.arange(len(ti)), k)
    hx = tipx[hid] + rng.normal(0, 3.5, len(hid)); hy = tipy[hid] + rng.normal(0, 3.5, len(hid))
    hcol = np.array([[0.52, 0.41, 0.25], [0.48, 0.36, 0.20], [0.42, 0.28, 0.18]], np.float32)
    hc = hcol[rng.integers(0, 3, len(hid))] * rng.uniform(0.9, 1.1, len(hid))[:, None]
    hz = (zcb[ti][hid] * 0.3 + 0.006).astype(np.float32)
    hang = rng.uniform(0, np.pi, len(hid)); hr = rng.uniform(2.5, 5.0, len(hid))

    def hz_fn(b, U, V, px, py):
        cr, sr = np.cos(hang[b]), np.sin(hang[b])
        u = U * cr + V * sr; v = (-U * sr + V * cr) / 0.38
        q = u * u + v * v
        return np.where(q < 1, hz[b] + 0.002 * np.sqrt(np.clip(1 - q, 0, 1)), -np.inf).astype(np.float32)

    _draw_blobs(zb, hx, hy, hr, hz_fn,
                lambda b, U, V, px, py: (hc[b] * (1.05 - 0.25 * (U * U + V * V))[:, None]).astype(np.float32))
    # cavity shading down to the tussock scale (8-25 cm): it is what is left of the sward's
    # self-shadowing once the texture is mip-mapped at 40-150 m, so keep it fairly strong
    return _finish_texture('dry_grass', zb, n, px_m, ao=[(1.2, 55.0), (5.0, 16.0), (16.0, 6.0), (45.0, 3.0)],
                           normal_gain=0.3)


def _poly_walks(rng, n, count, step, length_rng, turn_sd, start=None, branch_p=0.0):
    """Meandering crack paths (pixel units) as a list of (K, 2) arrays."""
    out = []
    for i in range(count):
        p = rng.uniform(0, n, 2) if start is None else np.array(start[i], float)
        a = rng.uniform(0, 2 * np.pi)
        K = int(rng.uniform(*length_rng) / step)
        pts = [p.copy()]
        for _ in range(K):
            a += rng.normal(0, turn_sd)
            p = p + step * np.array([math.cos(a), math.sin(a)])
            pts.append(p.copy())
            if branch_p and rng.random() < branch_p:
                b = p.copy(); ba = a + rng.choice([-1, 1]) * rng.uniform(0.6, 1.3)
                bp = [b.copy()]
                for _ in range(int(rng.uniform(8, 40))):
                    ba += rng.normal(0, turn_sd)
                    b = b + step * np.array([math.cos(ba), math.sin(ba)])
                    bp.append(b.copy())
                out.append(np.array(bp))
        out.append(np.array(pts))
    return out


def _mask_polys(n, polys, widths, step=0.5, wrap=True):
    """Rasterise polylines into a coverage mask (0/1) of shape (n, n)."""
    zb = _ZBuf(n, n, 1, wrap)
    xs, ys, txs, tys, ws = [], [], [], [], []
    for P, w in zip(polys, widths):
        x, y, tx, ty, t = _resample_poly(P, step)
        xs.append(x); ys.append(y); txs.append(tx); tys.append(ty)
        ws.append(np.full(len(x), w) if np.isscalar(w) else w(t))
    if not xs:
        return np.zeros((n, n))
    px, py, s, k = _expand(np.concatenate(xs), np.concatenate(ys), np.concatenate(txs), np.concatenate(tys),
                           np.concatenate(ws), step)
    zb.put(px, py, np.ones(len(px), np.float32), np.ones((len(px), 1), np.float32))
    return zb.col.reshape(n, n)


def tex_asphalt(seed=303):
    """Worn residential asphalt: exposed aggregate, fine cracks, sealed cracks, a faint patch, oil."""
    n = TEX_RES['asphalt']; px_m = TILE_M['asphalt'] / n
    rng = np.random.default_rng(seed)
    ox = _norm(C.fbm_tileable((n, n), octaves=6, base_freq=6, persistence=0.6, seed=seed + 1))
    fine = C.gaussian_blur_wrap(rng.random((n, n)), 0.6)
    binder = 0.043 * (1 + 0.08 * ox) * (0.85 + 0.3 * fine)
    col = np.repeat(binder[..., None], 3, -1) * np.array([1.0, 1.0, 1.03])
    H = 0.0004 * (fine - 0.5)
    # two aggregate gradings: tightly packed angular stones (shrunken Voronoi cells)
    for cells, frac, gap0, hgt, sd in ((400, 0.8, 0.10, 0.0012, 11), (170, 0.45, 0.08, 0.0020, 12)):
        F1, F2, ID = _worley(n, cells, seed + sd)
        has = _hash01(ID, ID * 7 + 3, sd) < frac
        gap = gap0 + 0.22 * _hash01(ID, 11, sd)
        edge = (F2 - F1) + 0.05 * (fine - 0.5)
        stone = has & (edge > gap)
        tone = _hash01(ID, 5, sd + 1)
        sc = np.where(tone < 0.55, 0.052, np.where(tone < 0.85, 0.072, np.where(tone < 0.96, 0.10, 0.038)))
        warm = _hash01(ID, 9, sd + 2)
        scol = np.stack([sc * (1.0 + 0.08 * warm), sc * (1.0 + 0.03 * warm), sc * (1.02 - 0.05 * warm)], -1)
        scol *= (0.88 + 0.24 * fine)[..., None]
        dome = np.clip((edge - gap) / 0.15, 0, 1) ** 0.5
        col = np.where(stone[..., None], scol * (0.92 + 0.12 * dome)[..., None], col)
        H = np.where(stone, np.maximum(H, hgt * (0.3 + 0.7 * dome)), H)
    # voids / pits between stones
    pits = rng.integers(0, n * n, 30000)
    Hf = H.ravel(); Cf = col.reshape(-1, 3)
    Hf[pits] -= 0.0015; Cf[pits] *= 0.6
    # many short hairline cracks, evenly spread (no tile-scale landmark), and short sealed runs
    cracks = _poly_walks(rng, n, 34, 2.5, (60, 320), 0.32, branch_p=0.02)
    cmask = _mask_polys(n, cracks, [rng.uniform(1.0, 1.7) for _ in cracks])
    seal_paths = _poly_walks(rng, n, 5, 3.0, (200, 520), 0.10)
    smask = _mask_polys(n, seal_paths, [rng.uniform(5, 8) for _ in seal_paths])
    smask = np.clip(C.gaussian_blur_wrap(smask, 1.5) * 1.15, 0, 1)
    scrk = np.zeros((n, n))
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    # patchy tonal repairs / wear (mid frequency, low contrast)
    patch = _smooth(0.9, 1.8, _norm(C.fbm_tileable((n, n), octaves=3, base_freq=10, seed=seed + 6)))
    pedge = np.zeros((n, n))
    # oil drips
    oil = np.zeros((n, n))
    for _ in range(14):
        ox_, oy_ = rng.uniform(0, n, 2); s_ = rng.uniform(5, 26)
        ddx = (xx - ox_ + n / 2) % n - n / 2; ddy = (yy - oy_ + n / 2) % n - n / 2
        oil += rng.uniform(0.2, 0.5) * np.exp(-(ddx ** 2 + ddy ** 2) / (2 * s_ ** 2))
    oil = np.clip(oil * (0.7 + 0.6 * fine), 0, 0.7)

    def colpost(c, Hh):
        c = c * (1 - 0.10 * patch)[..., None]
        c = c * (1 - 0.40 * cmask)[..., None]
        c = c * (1 - 0.45 * oil)[..., None]
        tar = np.array([0.030, 0.030, 0.032])
        c = c * (1 - 0.5 * smask[..., None]) + tar * (0.9 + 0.2 * fine[..., None]) * 0.5 * smask[..., None]
        return c

    def hpost(Hh):
        Hh = Hh - 0.0015 * cmask
        Hh = Hh * (1 - 0.3 * patch)
        blur = C.gaussian_blur_wrap(Hh, 4)
        Hh = Hh * (1 - smask) + (blur + 0.0006) * smask
        return Hh

    zb = _ZBuf(n, n, 3, True, H, col)
    return _finish_texture('asphalt', zb, n, px_m, ao=[(1.0, 220.0), (4.0, 60.0)], normal_gain=0.45,
                           blur_col=0.45, col_post=colpost, h_post=hpost)


def tex_concrete(seed=404):
    """Broom-finished curb / sidewalk concrete with a control joint along U = 0 (every TILE_M m)."""
    n = TEX_RES['concrete']; px_m = TILE_M['concrete'] / n
    rng = np.random.default_rng(seed)
    mott = _norm(C.fbm_tileable((n, n), octaves=6, base_freq=8, persistence=0.6, seed=seed + 1))
    mid = _norm(C.fbm_tileable((n, n), octaves=5, base_freq=14, persistence=0.55, seed=seed + 2))
    fine = C.gaussian_blur_wrap(rng.random((n, n)), 0.6)
    broom = _norm(_aniso_blur(rng.standard_normal((n, n)), 0.8, 9, 0.0) +
                  0.6 * _aniso_blur(rng.standard_normal((n, n)), 1.2, 16, 0.06) +
                  0.6 * _aniso_blur(rng.standard_normal((n, n)), 1.2, 16, -0.06))
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    dj = np.minimum(xx, n - xx)                      # distance to the joint at U = 0
    tooled = _smooth(55, 30, dj)                       # smooth trowelled band each side of joint
    groove = np.exp(-(dj / 4.0) ** 2)
    H = (0.00035 * broom * (1 - tooled) + 0.0004 * (mid * 0.5) + 0.0002 * (fine - 0.5)
         - 0.009 * groove - 0.0006 * _smooth(12, 5, dj))
    base = np.array([0.345, 0.335, 0.31])
    col = base * (1 + 0.06 * mott[..., None] + 0.035 * mid[..., None]) * (0.95 + 0.1 * fine[..., None])
    col *= (1 + 0.03 * broom * (1 - tooled))[..., None]
    # sand / aggregate specks and pinholes
    sp = rng.integers(0, n * n, 90000)
    cf = col.reshape(-1, 3); hf = H.ravel()
    tone = rng.random(len(sp))
    cf[sp] *= np.where(tone < 0.5, 0.75, 1.18)[:, None]
    ph = rng.integers(0, n * n, 9000)
    cf[ph] *= 0.35; hf[ph] -= 0.0012
    # stains: water/dirt blotches, rust dots, grime collecting in the joint
    st = _smooth(0.8, 2.4, _norm(C.fbm_tileable((n, n), octaves=5, base_freq=5, seed=seed + 4)))
    dirt = np.array([0.55, 0.47, 0.40])
    col = col * (1 - 0.30 * st[..., None]) + col * dirt * 0.30 * st[..., None]
    rust = np.zeros((n, n))
    for _ in range(5):
        rx, ry = rng.uniform(0, n, 2); rs = rng.uniform(3, 9)
        ddx = (xx - rx + n / 2) % n - n / 2; ddy = (yy - ry + n / 2) % n - n / 2
        rust += np.exp(-(ddx ** 2 + ddy ** 2) / (2 * rs ** 2))
    col = col * (1 - 0.4 * rust[..., None]) + np.array([0.30, 0.16, 0.07]) * 0.4 * rust[..., None]
    grime = groove + 0.4 * _smooth(20, 4, dj)
    col = col * (1 - 0.65 * np.clip(grime, 0, 1))[..., None]
    zb = _ZBuf(n, n, 3, True, H, col)
    return _finish_texture('concrete', zb, n, px_m, ao=[(1.0, 160.0), (5.0, 40.0)], normal_gain=0.5, blur_col=0.4)


def tex_rock(seed=505):
    """Weathered grey-brown sandstone / greywacke with fractures, lichen and dust."""
    n = TEX_RES['rock']; px_m = TILE_M['rock'] / n
    rng = np.random.default_rng(seed)
    big = C.fbm_tileable((n, n), octaves=7, base_freq=4, persistence=0.55, seed=seed + 1)
    mid = _norm(C.fbm_tileable((n, n), octaves=5, base_freq=16, persistence=0.55, seed=seed + 2))
    fine = C.gaussian_blur_wrap(rng.random((n, n)), 0.7)
    F1, F2, ID = _worley(n, 5, seed + 3)
    rid = 1 - np.abs(_norm(C.fbm_tileable((n, n), octaves=5, base_freq=5, persistence=0.5, seed=seed + 9)))
    frac = _smooth(0.93, 1.0, rid) * 0.7 + 0.3 * np.exp(-((F2 - F1) / 0.02) ** 2)
    H = 0.02 * (big - 0.5) + 0.003 * mid + 0.0012 * (fine - 0.5) - 0.006 * frac
    plate = _hash01(ID, 3, seed)
    H += 0.003 * (plate - 0.5)
    c0 = np.array([0.205, 0.19, 0.165]); c1 = np.array([0.26, 0.225, 0.18]); c2 = np.array([0.15, 0.145, 0.135])
    m1 = _smooth(-0.8, 1.2, mid)[..., None]
    col = c0 * (1 - m1) + c1 * m1
    col = col * (1 - 0.4 * _smooth(0.3, 0.9, plate)[..., None]) + c2 * 0.4 * _smooth(0.3, 0.9, plate)[..., None]
    col *= (0.80 + 0.40 * fine[..., None]) * (1 + 0.12 * mid[..., None])
    iron = _smooth(1.0, 2.2, _norm(C.fbm_tileable((n, n), octaves=5, base_freq=6, seed=seed + 4)))
    col = col * (1 - 0.45 * iron[..., None]) + np.array([0.30, 0.18, 0.09]) * 0.45 * iron[..., None]
    zb = _ZBuf(n, n, 3, True, H, col)
    flat = H.ravel().astype(np.float32)
    # mineral grains
    _pebbles(zb, rng, 40000, 0.5, 1.3, flat, np.array([[0.32, 0.30, 0.27], [0.10, 0.10, 0.09], [0.26, 0.20, 0.15]], np.float32),
             [0.5, 0.3, 0.2], sink=(0.3, 0.9), px_m=px_m, hfac=0.3)
    # lichen rosettes (pale grey-green, a few orange)
    nlch = 160
    lx = rng.uniform(0, n, nlch); ly = rng.uniform(0, n, nlch)
    lr = np.exp(rng.uniform(np.log(2.0), np.log(9), nlch))
    lc = np.where((rng.random(nlch) < 0.04)[:, None], np.array([0.30, 0.19, 0.10]),
                  np.array([0.27, 0.26, 0.22]) * rng.uniform(0.85, 1.05, nlch)[:, None]).astype(np.float32)
    lp = rng.uniform(0, 6.28, nlch)

    def lz(b, U, V, px, py):
        rho = np.sqrt(U * U + V * V); phi = np.arctan2(V, U)
        m = 1 + 0.18 * np.cos(5 * phi + lp[b]) + 0.1 * np.cos(9 * phi + 2 * lp[b])
        return np.where(rho < m, zb.lookup(flat, px, py) + 0.0003, -np.inf).astype(np.float32)

    _draw_blobs(zb, lx, ly, lr, lz,
                lambda b, U, V, px, py: (lc[b] * (0.85 + 0.3 * _hash01((px * 2).astype(int), (py * 2).astype(int), 3))[:, None]).astype(np.float32))

    def colpost(c, Hh):
        cav = np.clip((C.gaussian_blur_wrap(Hh, 6) - Hh) / 0.003, 0, 1)
        dust = np.array([0.27, 0.20, 0.13])
        return c * (1 - 0.5 * cav[..., None]) + dust * 0.5 * cav[..., None]

    return _finish_texture('rock', zb, n, px_m, ao=[(1.0, 300.0), (5.0, 80.0), (20.0, 15.0)], normal_gain=0.9,
                           col_post=colpost)


# =============================================================================
#                           ground-cover atlas
# =============================================================================
# name -> (x, y, w, h) pixel rect in the atlas (row 0 = top), physical (w_m, h_m)
ATLAS_LAYOUT = {}


def _layout():
    L = {}
    for i in range(4):
        L[f'oat{i}'] = (i * 160, 0, 160, 1024, 0.125, 0.80)
    for i in range(3):
        L[f'brome{i}'] = (640 + i * 160, 0, 160, 1024, 0.125, 0.80)
    for i in range(2):
        L[f'mustard{i}'] = (1120 + i * 320, 0, 320, 1024, 0.40, 1.28)
    L['fennel0'] = (1760, 0, 288, 1024, 0.36, 1.28)
    for i in range(6):
        L[f'leaves{i}'] = (i * 96, 1024, 96, 512, 0.075, 0.40)
    for i in range(4):
        L[f'foxtail{i}'] = (576 + i * 96, 1024, 96, 512, 0.075, 0.40)
    for i in range(2):
        L[f'thistle{i}'] = (960 + i * 256, 1024, 256, 512, 0.40, 0.80)
    for i in range(2):
        L[f'sprig{i}'] = (1472 + i * 288, 1024, 288, 512, 0.225, 0.40)
    for i in range(4):
        L[f'gleaf{i}'] = (i * 128, 1536, 128, 512, 0.10, 0.40)
    for i in range(2):
        L[f'ggrass{i}'] = (512 + i * 128, 1536, 128, 512, 0.10, 0.40)
    L['litter0'] = (768, 1536, 256, 256, 0.30, 0.30)
    L['litter1'] = (768, 1792, 256, 256, 0.30, 0.30)
    L['patch0'] = (1024, 1536, 512, 512, 0.50, 0.50)
    L['patch1'] = (1536, 1536, 512, 512, 0.50, 0.50)
    return L


ATLAS_LAYOUT.update(_layout())


def sprite_uv(name):
    """(u0, v0, u1, v1) in Blender/glTF UV space (v up) for an atlas sprite."""
    x, y, w, h, _, _ = ATLAS_LAYOUT[name]
    return x / ATLAS_RES, 1 - (y + h) / ATLAS_RES, (x + w) / ATLAS_RES, 1 - y / ATLAS_RES


class _Cell:
    """Paint one atlas sprite in metres (x centred, y up from the base), 2x supersampled."""

    def __init__(self, name, seed, ss=2, base_dark=True, base_len=0.10):
        """base_dark: True (0.38 darkening at the base), False/0 (none) or a float strength;
        base_len: height in metres over which the base darkening fades out."""
        x, y, w, h, wm, hm = ATLAS_LAYOUT[name]
        self.w_px, self.h_px, self.ss = w, h, ss
        self.W, self.H = w * ss, h * ss
        self.wm, self.hm = wm, hm
        self.mpp = hm / self.H
        self.rng = np.random.default_rng(seed)
        self.buf = []
        self.order = 0
        self.margin = 4 * ss * self.mpp
        self.base_dark = 0.38 if base_dark is True else float(base_dark or 0.0)
        self.base_len = base_len

    def px(self, x, y):
        return np.asarray(x) / self.mpp + self.W * 0.5, self.H - np.asarray(y) / self.mpp

    def stroke(self, pts, width, col, shade=0.25, gloss=0.0):
        """pts (K,2) metres; width: scalar, (w0, w1) taper or callable(t)->m;
        col: (3,) or (2,3) gradient along the stroke."""
        P = np.asarray(pts, float)
        if len(P) < 2:
            return
        X, Y = self.px(P[:, 0], P[:, 1])
        x, y, tx, ty, t = _resample_poly(np.stack([X, Y], 1), 0.5)
        if callable(width):
            w = np.asarray(width(t), float)
        elif np.ndim(width) == 1 and len(width) == 2:
            w = width[0] + (width[1] - width[0]) * t
        else:
            w = np.full(len(t), float(width))
        w = np.maximum(w / self.mpp, 0.0)
        col = np.asarray(col, float)
        c = col[None, :] * np.ones((len(t), 1)) if col.ndim == 1 else col[0] * (1 - t[:, None]) + col[1] * t[:, None]
        self.buf.append((x, y, tx, ty, w, c, np.full(len(t), self.order, np.float32),
                         np.full(len(t), shade, np.float32), np.full(len(t), gloss, np.float32)))
        self.order += 1

    def blob(self, c, length, width, angle, col, shape=0.8, shade=0.35, gloss=0.0):
        """Ellipse / teardrop drawn as a short stroke from c along angle."""
        c = np.asarray(c, float)
        p1 = c + length * np.array([math.cos(angle), math.sin(angle)])
        pts = np.linspace(c, p1, 6)
        self.stroke(pts, lambda t: width * np.sin(np.pi * np.clip(t, 0.0, 1.0)) ** shape + 1e-4, col, shade, gloss)

    def render(self):
        if not self.buf:
            return np.zeros((self.h_px, self.w_px, 4), np.float32)
        x, y, tx, ty, w, c, z, sh, gl = [np.concatenate([b[i] for b in self.buf]) for i in range(9)]
        px, py, s, k = _expand(x, y, tx, ty, w, 0.5)
        zb = _ZBuf(self.W, self.H, 4, wrap=False)
        ym = (self.H - py) * self.mpp
        cc = c[k] * (1 - sh[k, None] * s[:, None] ** 2)
        cc = cc * (1 + gl[k, None] * np.exp(-((s[:, None] + 0.35) / 0.25) ** 2))
        cc = cc * (0.94 + 0.12 * _hash01(px.astype(int), py.astype(int), 17))[:, None]
        if self.base_dark > 0:
            bd = self.base_dark
            cc = cc * ((1 - bd) + bd * _smooth(0.0, self.base_len, ym))[:, None]
            inside = (px >= self.margin / self.mpp) & (px < self.W - self.margin / self.mpp) & (py >= 2)
        else:
            mg = self.margin / self.mpp
            inside = (px >= mg) & (px < self.W - mg) & (py >= mg) & (py < self.H - mg)
        rgba = np.concatenate([cc, np.ones((len(cc), 1))], 1).astype(np.float32)
        zb.put(px[inside], py[inside], z[k][inside], rgba[inside])
        img = zb.col.reshape(self.H, self.W, 4)
        ss = self.ss
        img = img.reshape(self.h_px, ss, self.w_px, ss, 4)
        a = img[..., 3].mean((1, 3))
        rgb = (img[..., :3] * img[..., 3:4]).sum((1, 3)) / np.maximum(img[..., 3].sum((1, 3)), 1e-6)[..., None]
        return np.concatenate([rgb, a[..., None]], -1).astype(np.float32)


def _arc_pts(p0, ang, length, curv, n=24, wobble=0.0, rng=None):
    t = np.linspace(0, 1, n)
    th = ang + curv * t
    if wobble and rng is not None:
        th = th + wobble * np.cumsum(rng.normal(0, 1, n)) / math.sqrt(n)
    d = length / (n - 1)
    pts = np.zeros((n, 2)); pts[0] = p0
    pts[1:] = p0 + np.cumsum(np.stack([np.cos(th[:-1]), np.sin(th[:-1])], 1) * d, 0)
    return pts


def _point_at(pts, t):
    seg = np.hypot(*np.diff(pts, axis=0).T); cum = np.concatenate([[0], np.cumsum(seg)])
    d = t * cum[-1]
    return np.array([np.interp(d, cum, pts[:, 0]), np.interp(d, cum, pts[:, 1])])


def _straw_col(rng, k=None, bright=(0.95, 1.22)):   # v3: brighter cover straw (photo field)
    i = rng.choice(len(STRAW), p=STRAW_W) if k is None else k
    return STRAW[i] * rng.uniform(*bright) * (1 + rng.normal(0, 0.03, 3))


def _paint_leaf_blade(cell, base, ang, length, width, curv, col, rng, twist=True):
    pts = _arc_pts(np.asarray(base, float), ang, length, curv, 28, wobble=0.08, rng=rng)
    ph = rng.uniform(0, 6.28); fr = rng.uniform(5, 12)
    broken = rng.random() < 0.3

    def wf(t):
        tip = np.clip(1 - t ** 2.2, 0.0, 1) if not broken else np.clip(1 - t ** 6, 0.5, 1)
        tw = (0.55 + 0.45 * np.abs(np.cos(t * fr + ph))) if twist else 1.0
        return width * tip * tw
    tipc = col * rng.uniform(1.0, 1.15)
    cell.stroke(pts, wf, np.stack([col * 0.85, tipc]), shade=0.3)
    return pts


def _paint_culms(cell, rng, brome=False):
    k = rng.integers(2, 4)
    xs = np.linspace(-0.028, 0.028, k) + rng.normal(0, 0.006, k)
    order = rng.permutation(k)
    for i in order:
        _paint_oat(cell, rng, brome, float(xs[i]), rng.uniform(0.72, 1.0) if i else 1.0)
    for _ in range(rng.integers(1, 3)):
        _paint_leaf_blade(cell, [rng.uniform(-0.02, 0.02), 0.0], np.pi / 2 + rng.normal(0, 0.3), rng.uniform(0.12, 0.25),
                          rng.uniform(0.0045, 0.006), rng.normal(0, 0.8), _straw_col(rng) * 0.9, rng)


def _paint_oat(cell, rng, brome=False, x0=0.0, hs=1.0):
    h = rng.uniform(0.66, 0.77) * hs
    bend = rng.uniform(-0.02, 0.02) - 0.3 * x0
    ys = np.linspace(0, h, 30)
    stem = np.stack([x0 + bend * (ys / h) ** 2, ys], 1)
    if brome:
        stem[:, 0] += 0.035 * np.sign(bend + 1e-3) * _smooth(0.6, 1.0, ys / h) ** 2
    sc = _straw_col(rng, k=rng.choice([0, 1, 4]))
    cell.stroke(stem, (0.0042, 0.0026), np.stack([sc * 0.7, sc * 1.05]), shade=0.35, gloss=0.12)
    # nodes + leaves
    for yf in (0.18, 0.38, 0.55)[:rng.integers(2, 4)]:
        p = _point_at(stem, yf)
        side = rng.choice([-1, 1])
        lc = _straw_col(rng) * 0.95
        cell.stroke([p - [0, 0.002], p + [0, 0.004]], 0.006, sc * 0.55, shade=0.2)
        _paint_leaf_blade(cell, p, np.pi / 2 - side * rng.uniform(0.25, 0.7), rng.uniform(0.07, 0.17),
                          rng.uniform(0.004, 0.0058), -side * rng.uniform(-0.3, 1.4), lc, rng)
    # panicle
    y0 = h * rng.uniform(0.62, 0.70)
    nwh = rng.integers(4, 7)
    gl = np.array([0.48, 0.40, 0.27]) * rng.uniform(0.9, 1.05)
    awn = np.array([0.24, 0.16, 0.09])
    if brome:
        gl = np.array([0.42, 0.31, 0.20]) * rng.uniform(0.9, 1.08)
    for i in range(nwh):
        yf = (y0 + (h - y0) * i / nwh) / h
        p = _point_at(stem, min(yf, 0.995))
        for side in (-1, 1):
            if rng.random() < 0.25:
                continue
            blen = rng.uniform(0.02, 0.045) * (1.0 - 0.5 * i / nwh)
            if brome:
                blen *= 1.3
            a0 = np.pi / 2 - side * rng.uniform(0.5, 1.1)
            br = _arc_pts(p, a0, blen, -side * rng.uniform(0.6, 1.6) * (1.6 if brome else 1), 12)
            cell.stroke(br, 0.0014, sc * 0.9, shade=0.1)
            tip = br[-1]
            for j in range(rng.integers(1, 3)):
                hang = -np.pi / 2 + rng.normal(0, 0.35) + (side * 0.6 if brome else 0)
                ln = rng.uniform(0.018, 0.026) * (1.25 if brome else 1)
                cell.blob(tip, ln, 0.0052 if not brome else 0.0046, hang, gl * rng.uniform(0.9, 1.1), shape=0.7,
                          shade=0.35, gloss=0.18)
                mid = tip + 0.5 * ln * np.array([math.cos(hang), math.sin(hang)])
                aw = _arc_pts(mid, hang + rng.choice([-1, 1]) * rng.uniform(0.3, 0.9), rng.uniform(0.02, 0.035),
                              rng.normal(0, 0.8), 8)
                cell.stroke(aw, 0.0011, awn * rng.uniform(0.8, 1.2), shade=0.0)
    # top spikelet(s)
    top = stem[-1]
    cell.blob(top, 0.02, 0.005, -np.pi / 2 + rng.normal(0, 0.4), gl, shape=0.7, gloss=0.18)


def _paint_leaves(cell, rng, green=False):
    nb = rng.integers(5, 9)
    for _ in range(nb):
        base = np.array([rng.uniform(-0.012, 0.012), 0.0])
        ang = np.pi / 2 + rng.normal(0, 0.18)
        L = rng.uniform(0.18, 0.37)
        if green:
            col = GREEN[rng.integers(0, 3)] * rng.uniform(0.85, 1.2) if rng.random() < 0.8 else _straw_col(rng) * 0.9
            w = rng.uniform(0.004, 0.0065)
        else:
            col = _straw_col(rng); w = rng.uniform(0.0045, 0.0065)
        _paint_leaf_blade(cell, base, ang, L, w, rng.normal(0, 0.45), col, rng, twist=not green)


def _paint_foxtail(cell, rng):
    ns = rng.integers(2, 4)
    for _ in range(ns):
        h = rng.uniform(0.22, 0.37)
        x0 = rng.uniform(-0.012, 0.012)
        stem = _arc_pts(np.array([x0, 0.0]), np.pi / 2 + rng.normal(0, 0.12), h, rng.normal(0, 0.35), 24)
        sc = _straw_col(rng, k=rng.choice([0, 1, 4]))
        cell.stroke(stem, (0.0032, 0.0024), np.stack([sc * 0.7, sc]), shade=0.3, gloss=0.1)
        # dense bristly spike
        sl = rng.uniform(0.045, 0.07)
        tip = stem[-1]; d = stem[-1] - stem[-3]; a = math.atan2(d[1], d[0])
        spike = _arc_pts(tip, a, sl, rng.normal(0, 0.3), 10)
        body = np.array([0.44, 0.36, 0.23]) * rng.uniform(0.9, 1.08)
        cell.stroke(spike, lambda t: 0.0068 * np.sin(np.pi * (0.15 + 0.85 * t)) ** 0.4, body, shade=0.4, gloss=0.15)
        for i in range(16):
            p = _point_at(spike, i / 16.0)
            for side in (-1, 1):
                aa = a + side * rng.uniform(0.3, 0.55)
                L = rng.uniform(0.012, 0.022)
                cell.stroke([p, p + L * np.array([math.cos(aa), math.sin(aa)])], 0.0011,
                            body * rng.uniform(0.95, 1.15), shade=0.0)


def _paint_branching(cell, rng, kind):
    """Dry mustard / fennel stalks (tall, branched, seed pods or umbels)."""
    h = rng.uniform(1.0, 1.24)
    stalk_c = np.array([0.27, 0.225, 0.17]) * rng.uniform(0.85, 1.1)
    if kind == 'fennel':
        stalk_c = np.array([0.26, 0.21, 0.15]) * rng.uniform(0.85, 1.1)
    stem = _arc_pts(np.array([rng.uniform(-0.02, 0.02), 0.0]), np.pi / 2 + rng.normal(0, 0.04), h,
                    rng.normal(0, 0.12), 40, wobble=0.04, rng=rng)
    w0 = 0.009 if kind == 'fennel' else 0.0075
    cell.stroke(stem, (w0, 0.003), np.stack([stalk_c * 0.75, stalk_c * 1.05]), shade=0.4, gloss=0.08)
    pod_c = np.array([0.28, 0.235, 0.175])
    tips = [stem[-1]]
    nb = rng.integers(8, 13) if kind == 'mustard' else rng.integers(3, 6)
    branches = []
    for i in range(nb):
        tf = rng.uniform(0.35, 0.88)
        p = _point_at(stem, tf)
        side = 1 if i % 2 == 0 else -1
        L = rng.uniform(0.15, 0.36) * (1.15 - tf * 0.6)
        br = _arc_pts(p, np.pi / 2 - side * rng.uniform(0.35, 0.7), L, side * rng.uniform(0.1, 0.5), 18)
        # keep inside the card
        br[:, 0] = np.clip(br[:, 0], -cell.wm / 2 + 0.01, cell.wm / 2 - 0.01)
        cell.stroke(br, (0.0050, 0.0026), stalk_c * rng.uniform(0.9, 1.1), shade=0.35)
        branches.append(br); tips.append(br[-1])
        if kind == 'mustard' and rng.random() < 0.6:
            q = _point_at(br, rng.uniform(0.3, 0.7))
            sb = _arc_pts(q, np.pi / 2 - side * rng.uniform(0.2, 0.5), L * 0.5, side * 0.3, 10)
            sb[:, 0] = np.clip(sb[:, 0], -cell.wm / 2 + 0.01, cell.wm / 2 - 0.01)
            cell.stroke(sb, (0.0034, 0.0022), stalk_c, shade=0.3)
            branches.append(sb)
    if kind == 'mustard':
        branches.append(stem[int(len(stem) * 0.6):])
        for br in branches:
            seg = np.hypot(*np.diff(br, axis=0).T).sum()
            npods = int(seg / 0.011)
            for j in range(npods):
                tf = 0.25 + 0.75 * j / max(npods, 1)
                p = _point_at(br, tf)
                q = _point_at(br, min(tf + 0.02, 1.0))
                a = math.atan2(*(q - p)[::-1])
                for side in (-1, 1):
                    if rng.random() < 0.3:
                        continue
                    aa = a + side * rng.uniform(0.15, 0.35)
                    L = rng.uniform(0.012, 0.02)
                    pc = pod_c * rng.uniform(0.8, 1.2)
                    if rng.random() < 0.15:
                        pc = np.array([0.50, 0.47, 0.41])
                    cell.stroke([p, p + L * np.array([math.cos(aa), math.sin(aa)])], (0.0028, 0.0020), pc,
                                shade=0.3, gloss=0.1)
    else:  # fennel umbels
        for tip in tips:
            nr = rng.integers(12, 22)
            for r in range(nr):
                aa = np.pi / 2 + rng.uniform(-1.2, 1.2)
                L = rng.uniform(0.03, 0.065)
                e = tip + L * np.array([math.cos(aa), math.sin(aa)])
                e[0] = np.clip(e[0], -cell.wm / 2 + 0.01, cell.wm / 2 - 0.01)
                cell.stroke([tip, e], 0.0013, stalk_c * 1.1, shade=0.0)
                for s_ in range(rng.integers(3, 7)):
                    sa = np.pi / 2 + rng.uniform(-1.3, 1.3)
                    cell.blob(e, rng.uniform(0.004, 0.007), 0.0028, sa, np.array([0.17, 0.12, 0.075]) * rng.uniform(0.8, 1.3),
                              shape=0.6)


def _paint_thistle(cell, rng):
    stem_c = np.array([0.31, 0.28, 0.23]) * rng.uniform(0.9, 1.05)
    spine_c = np.array([0.44, 0.37, 0.22])
    head_c = np.array([0.36, 0.30, 0.21])

    def branch(p, a, L, depth):
        pts = _arc_pts(p, a, L, rng.normal(0, 0.3), 10)
        pts[:, 0] = np.clip(pts[:, 0], -cell.wm / 2 + 0.015, cell.wm / 2 - 0.015)
        cell.stroke(pts, (0.0060 * (0.8 ** (3 - depth)), 0.0042 * (0.8 ** (3 - depth))), stem_c, shade=0.35)
        if depth == 0 or L < 0.04:
            e = pts[-1]
            cell.blob(e - [0, 0.005], 0.013, 0.010, np.pi / 2, head_c * rng.uniform(0.85, 1.1), shape=0.7)
            for k in range(rng.integers(6, 11)):
                aa = rng.uniform(0, 2 * np.pi)
                sl = rng.uniform(0.014, 0.026)
                c0 = e + [0, 0.0015]
                cell.stroke([c0, c0 + sl * np.array([math.cos(aa), math.sin(aa)])], (0.0024, 0.0012), spine_c, shade=0.0)
            if rng.random() < 0.4:
                cell.blob(e + [0, 0.004], 0.008, 0.009, np.pi / 2, np.array([0.46, 0.43, 0.39]), shape=0.5)
            return
        for side in (-1, 1):
            branch(pts[-1], a + side * rng.uniform(0.25, 0.6), L * rng.uniform(0.55, 0.75), depth - 1)

    h0 = rng.uniform(0.22, 0.32)
    branch(np.array([0.0, 0.0]), np.pi / 2 + rng.normal(0, 0.05), h0, 3)
    # a second low stem
    branch(np.array([rng.uniform(-0.02, 0.02), 0.0]), np.pi / 2 + rng.choice([-1, 1]) * 0.35, h0 * 0.7, 2)


def _paint_sprig(cell, rng):
    """Bushy grey-green weed branch with narrow leaves."""
    stems = []
    for i in range(rng.integers(2, 4)):
        st = _arc_pts(np.array([rng.uniform(-0.01, 0.01), 0.0]), np.pi / 2 + rng.normal(0, 0.25),
                      rng.uniform(0.25, 0.37), rng.normal(0, 0.5), 20, wobble=0.1, rng=rng)
        st[:, 0] = np.clip(st[:, 0], -cell.wm / 2 + 0.015, cell.wm / 2 - 0.015)
        sc = np.array([0.10, 0.11, 0.065]) * rng.uniform(0.9, 1.3)
        cell.stroke(st, (0.003, 0.0015), sc, shade=0.3)
        stems.append(st)
    for st in stems:
        nl = rng.integers(22, 36)
        for j in range(nl):
            tf = rng.uniform(0.12, 1.0)
            p = _point_at(st, tf)
            a = np.pi / 2 + rng.choice([-1, 1]) * rng.uniform(0.4, 1.2) + rng.normal(0, 0.15)
            L = rng.uniform(0.016, 0.036) * (1.15 - 0.4 * tf)
            col = GREEN[rng.integers(0, 3)] * rng.uniform(0.85, 1.35)
            if rng.random() < 0.1:
                col = np.array([0.24, 0.21, 0.10])
            pts = _arc_pts(p, a, L, rng.normal(0, 0.6), 8)
            cell.stroke(pts, lambda t, w=rng.uniform(0.004, 0.0068): w * np.sin(np.pi * np.clip(t * 0.92 + 0.04, 0, 1)) ** 0.6,
                        np.stack([col * 0.9, col * 1.1]), shade=0.35, gloss=0.08)


def _paint_gleaf(cell, rng):
    """Lobed, toothed basal leaves (wild radish / mustard / filaree rosette), mixed greens."""
    for _ in range(rng.integers(2, 4)):
        L = rng.uniform(0.16, 0.36)
        mid = _arc_pts(np.array([rng.uniform(-0.012, 0.012), 0.0]), np.pi / 2 + rng.normal(0, 0.15), L,
                       rng.normal(0, 0.4), 20)
        col = GREEN[rng.integers(0, 3)] * rng.uniform(0.75, 1.2)
        if rng.random() < 0.25:
            col = col * np.array([1.25, 0.95, 0.9])          # sun-stressed / reddish
        nl = rng.integers(4, 8)
        for j in range(nl):
            tf = 0.25 + 0.7 * j / nl + rng.normal(0, 0.03)
            p = _point_at(mid, min(tf, 1.0))
            for side in (-1, 1):
                if rng.random() < 0.15:
                    continue
                lw = (0.012 + 0.03 * tf) * rng.uniform(0.7, 1.15)
                a = np.pi / 2 - side * rng.uniform(0.6, 1.3) + rng.normal(0, 0.15)
                ph = rng.uniform(0, 6.28)
                pts = _arc_pts(p, a, lw * 1.25, side * rng.uniform(0.2, 0.9), 10)
                cell.stroke(pts, lambda t, w=lw * 0.7, ph=ph: w * np.sin(np.pi * np.clip(t, 0, 1)) ** 0.7
                            * (0.8 + 0.2 * np.abs(np.sin(t * 11 + ph))),
                            np.stack([col * 0.85, col * rng.uniform(0.95, 1.2)]), shade=0.3, gloss=0.05)
        tip = mid[-1]
        cell.stroke(_arc_pts(tip - 0.03 * (mid[-1] - mid[-4]) / (np.linalg.norm(mid[-1] - mid[-4]) + 1e-9),
                             math.atan2(*(mid[-1] - mid[-4])[::-1]), 0.05, rng.normal(0, 0.3), 8),
                    lambda t: 0.028 * np.sin(np.pi * np.clip(t, 0, 1)) ** 0.7, col, shade=0.3)
        cell.stroke(mid, (0.0045, 0.0015), col * 1.3 + 0.015, shade=0.2)


def _paint_patch(cell, rng):
    """Band of mixed dry grass for cheap distant field cards (0.5 m wide sprite)."""
    # The top edge follows a random height profile (ragged, with dips and a few emergent seed
    # stalks) so that overlapping cards never form the even "lozenge" bands of a clipped hedge.
    hw = cell.wm / 2 - 0.012
    tall = rng.uniform(0.40, 0.48)
    # notches 3-10 cm wide and deep enough to survive mip-mapping (at 30-45 m the card is ~16-32 px)
    kx = rng.uniform(10, 40, 6); px_ = rng.uniform(0, 6.28, 6); ax = rng.uniform(0.4, 1.0, 6)
    prof = lambda x: 0.5 + 0.5 * np.tanh(2.6 * sum(a * np.sin(k * x + p) for a, k, p in zip(ax, kx, px_)) / ax.sum())
    head_c = np.array([0.45, 0.35, 0.21])
    for i in range(340):
        x = rng.uniform(-hw, hw)
        taper = float(_smooth(hw, 0.5 * hw, abs(x)))     # thin out and lower towards the card sides
        if rng.random() > 0.2 + 0.8 * taper:
            continue
        # most blades reach the local profile height, so the averaged alpha stays above the 0.5
        # cut right up to the ragged top (a flat-topped, notched envelope, not a dome)
        top = tall * (0.22 + 0.78 * prof(x)) * (0.7 + 0.3 * taper)
        h = top * rng.uniform(0.5, 1.0) ** 0.45
        a = np.pi / 2 + rng.normal(0, 0.22) + 0.35 * (1 - taper) * math.copysign(1.0, x)
        col = _straw_col(rng, bright=(0.75, 1.08))
        pts = _arc_pts(np.array([x, 0.0]), a, h, rng.normal(0, 0.5), 16, wobble=0.05, rng=rng)
        pts[:, 0] = np.clip(pts[:, 0], -hw, hw)
        cell.stroke(pts, (rng.uniform(0.0030, 0.0042), 0.0016), np.stack([col * 0.78, col * 1.04]), shade=0.3)
        if h > 0.16 and rng.random() < 0.3:
            tip = pts[-1]
            for j in range(rng.integers(1, 4)):
                cell.blob(tip + rng.normal(0, 0.006, 2), rng.uniform(0.009, 0.016), 0.0042,
                          -np.pi / 2 + rng.normal(0, 0.6), head_c * rng.uniform(0.85, 1.1), shape=0.7, gloss=0.1)
    # emergent stalks with nodding panicles (break the silhouette)
    for i in range(rng.integers(5, 9)):
        x = rng.uniform(-hw * 0.9, hw * 0.9)
        h = rng.uniform(0.85, 1.0) * (cell.hm - 0.02)
        st = _arc_pts(np.array([x, 0.0]), np.pi / 2 + rng.normal(0, 0.12), h, rng.normal(0, 0.3), 20)
        st[:, 0] = np.clip(st[:, 0], -hw, hw)
        sc = _straw_col(rng, k=rng.choice([1, 2, 4]))
        cell.stroke(st, (0.0028, 0.0014), np.stack([sc * 0.75, sc]), shade=0.25)
        for j in range(rng.integers(3, 7)):
            p = _point_at(st, rng.uniform(0.8, 1.0))
            side = rng.choice([-1, 1])
            br = _arc_pts(p, np.pi / 2 - side * rng.uniform(0.5, 1.3), rng.uniform(0.02, 0.05), -side * rng.uniform(0.8, 2.0), 8)
            br[:, 0] = np.clip(br[:, 0], -hw, hw)
            cell.stroke(br, 0.0012, sc * 0.9, shade=0.0)
            cell.blob(br[-1], rng.uniform(0.008, 0.014), 0.0038, -np.pi / 2 + rng.normal(0, 0.5),
                      head_c * rng.uniform(0.85, 1.05), shape=0.7)
    for i in range(70):
        x = rng.uniform(-hw, hw) * 0.85
        _paint_leaf_blade(cell, [x, 0.0], np.pi / 2 + rng.normal(0, 0.6), rng.uniform(0.05, 0.16) * (0.6 + 0.6 * prof(x)),
                          rng.uniform(0.004, 0.006), rng.normal(0, 1.0), _straw_col(rng) * 0.85, rng)


def _paint_litter(cell, rng):
    """Top view of loose straw fragments, a twig and a leaf or two (for flat litter cards)."""
    hw = cell.wm / 2 - 0.01
    # short, curled and kinked fragments (the photo's lot litter is curly, not straight sticks);
    # denser towards the middle so the card edge dissolves
    for i in range(90):
        rr = hw * 0.85 * math.sqrt(rng.random()) ** 1.3; aa = rng.uniform(0, 2 * np.pi)
        c = np.array([rr * math.cos(aa), cell.hm / 2 + rr * math.sin(aa)])
        a = rng.uniform(0, 2 * np.pi)
        L = float(np.clip(np.exp(rng.normal(np.log(0.04), 0.5)), 0.012, 0.12))
        p0 = c - 0.5 * L * np.array([math.cos(a), math.sin(a)])
        pts = _arc_pts(p0, a, L, rng.normal(0, 1.1), 12, wobble=0.2, rng=rng)
        pts[:, 0] = np.clip(pts[:, 0], -hw, hw); pts[:, 1] = np.clip(pts[:, 1], 0.01, cell.hm - 0.01)
        col = _straw_col(rng, bright=(0.72, 1.02))
        cell.stroke(pts, rng.uniform(0.003, 0.0052), np.stack([col * 0.9, col * 1.02]), shade=0.35, gloss=0.08)
    for i in range(rng.integers(1, 3)):
        c = rng.uniform(-hw * 0.6, hw * 0.6, 2) + np.array([0, cell.hm / 2])
        a = rng.uniform(0, 2 * np.pi)
        tw = _arc_pts(c, a, rng.uniform(0.06, 0.12), rng.normal(0, 0.4), 10)
        tw[:, 0] = np.clip(tw[:, 0], -hw, hw); tw[:, 1] = np.clip(tw[:, 1], 0.01, cell.hm - 0.01)
        cell.stroke(tw, (0.0045, 0.003), np.array([0.14, 0.10, 0.07]) * rng.uniform(0.8, 1.3), shade=0.4)


def _pushpull_fill(rgb, a):
    """Fill RGB under alpha=0 from nearby opaque texels (avoids dark fringes in mips)."""
    h, w, _ = rgb.shape
    pyr = []
    c = rgb * a[..., None]; wt = a.copy()
    while True:
        pyr.append((c, wt))
        if c.shape[0] <= 1 or c.shape[1] <= 1:
            break
        c = c.reshape(c.shape[0] // 2, 2, c.shape[1] // 2, 2, 3).sum((1, 3))
        wt = wt.reshape(wt.shape[0] // 2, 2, wt.shape[1] // 2, 2).sum((1, 3))
    c, wt = pyr[-1]
    fill = c / np.maximum(wt, 1e-6)[..., None]
    for c, wt in reversed(pyr[:-1]):
        up = np.repeat(np.repeat(fill, 2, 0), 2, 1)
        cur = c / np.maximum(wt, 1e-6)[..., None]
        fill = np.where((wt > 0)[..., None], cur, up)
    return np.where((a > 0)[..., None], rgb, fill)


_BASE_DARK = {'litter': False, 'patch': 0.16}   # base darkening per sprite kind (True = 0.38)


def paint_atlas(seed=606):
    painters = {
        'oat': lambda c, r: _paint_culms(c, r, False), 'brome': lambda c, r: _paint_culms(c, r, True),
        'mustard': lambda c, r: _paint_branching(c, r, 'mustard'), 'fennel': lambda c, r: _paint_branching(c, r, 'fennel'),
        'leaves': lambda c, r: _paint_leaves(c, r, False), 'foxtail': _paint_foxtail, 'thistle': _paint_thistle,
        'sprig': _paint_sprig, 'gleaf': _paint_gleaf, 'ggrass': lambda c, r: _paint_leaves(c, r, True),
        'patch': _paint_patch, 'litter': _paint_litter,
    }
    atlas = np.zeros((ATLAS_RES, ATLAS_RES, 4), np.float32)
    for i, (name, (x, y, w, h, wm, hm)) in enumerate(sorted(ATLAS_LAYOUT.items())):
        kind = name.rstrip('0123456789')
        cell = _Cell(name, seed + 37 * i, base_dark=_BASE_DARK.get(kind, True), base_len=0.06 if kind == 'patch' else 0.10)
        painters[kind](cell, cell.rng)
        atlas[y:y + h, x:x + w] = cell.render()
    rgb = _pushpull_fill(atlas[..., :3], atlas[..., 3])
    out = np.concatenate([C.linear_to_srgb(np.clip(rgb, 0, 1)), atlas[..., 3:4]], -1)
    C.save_image(ATLAS_NAME, out)
    a = atlas[..., 3] > 0.5
    return {'coverage': round(float(a.mean()), 4),
            'opaque_mean_lin': [round(float(v), 4) for v in atlas[..., :3][a].mean(0)]}


# =============================================================================
#                         texture cache / materials
# =============================================================================
_TEXTURES = {'dirt': tex_dirt, 'dry_grass': tex_dry_grass, 'asphalt': tex_asphalt,
             'concrete': tex_concrete, 'rock': tex_rock}


def texture_files():
    files = [f'ground_{k}_{s}.png' for k in _TEXTURES for s in ('basecolor', 'normal')]
    return files + [ATLAS_NAME]


# v4: mid-scale contrast (straw pieces and the gaps between them, asphalt patching). The photo's
# lot and road read about twice as contrasty as v3's (box value std 16.6 vs 7.9, 5.2 vs 2.3): the
# v3 textures' fine detail is lost to mip filtering at grazing angles, while 3-60 mm structure
# survives. Band-pass between sigma s1 and s2 (texture px) multiplied by k, periodic (tileable),
# applied in linear light, mean preserved.
DETAIL_BOOST = {'dirt': (1.9, 2.5, 40.0), 'asphalt': (1.6, 2.0, 60.0), 'dry_grass': (1.35, 2.5, 40.0)}


def _periodic_blur(a, sigma):
    h, w = a.shape[:2]
    fy = np.fft.fftfreq(h)[:, None]; fx = np.fft.fftfreq(w)[None, :]
    g = np.exp(-2 * (math.pi * sigma) ** 2 * (fx * fx + fy * fy))
    return np.real(np.fft.ifft2(np.fft.fft2(a, axes=(0, 1)) * g[..., None], axes=(0, 1)))


def _boost_detail(name, k, s1, s2):
    path = C.tex_path(name)
    img = C.read_image(path)
    rgb = C.srgb_to_linear(img[..., :3].astype(np.float64))
    band = _periodic_blur(rgb, s1) - _periodic_blur(rgb, s2)
    out = np.clip(rgb + (k - 1.0) * band, 0.0, 1.0)
    C.save_image(name, C.linear_to_srgb(out))
    return {'k': k, 'band_std_lin': round(float(band.std()), 4)}


def ensure_textures(force=False, verbose=True):
    """Generate the ground_* textures unless an up-to-date cache exists. Returns stats."""
    stamp = C.tex_path(_STAMP)
    if not force and stamp.exists():
        try:
            info = json.loads(stamp.read_text())
            if info.get('version') == TEX_VERSION and all(C.tex_path(f).exists() for f in texture_files()):
                return info
        except Exception:
            pass
    info = {'version': TEX_VERSION, 'stats': {}}
    for key, fn in _TEXTURES.items():
        t0 = time.time()
        info['stats'][key] = fn()
        if key in DETAIL_BOOST:
            info['stats'][key]['detail_boost'] = _boost_detail(f'ground_{key}_basecolor.png', *DETAIL_BOOST[key])
        info['stats'][key]['seconds'] = round(time.time() - t0, 1)
        if verbose:
            print(f'[ground] texture {key}: {info["stats"][key]}', flush=True)
    t0 = time.time()
    info['stats']['atlas'] = paint_atlas()
    info['stats']['atlas']['seconds'] = round(time.time() - t0, 1)
    if verbose:
        print(f'[ground] atlas: {info["stats"]["atlas"]}', flush=True)
    stamp.write_text(json.dumps(info, indent=1))
    return info


def build_ground_materials(force_textures=False) -> dict:
    """Create (or refresh) the ground materials. Keys: dirt, dry_grass, asphalt, concrete, rock, cover.

    All use UVMap with world-scale UVs (UV = world_xy / TILE_M[key]) and multiply
    the colour attribute 'tint' into the base colour (white = texture as-is).
    """
    ensure_textures(force_textures)
    # (name, roughness, normal strength, specular). Specular stays at the glTF default (IOR 1.5):
    # the Blender exporter drops a lone IOR change, so anything else would make Cycles and
    # three.js disagree. (IOR 1.3 was tested: ~10% less grazing desaturation in Cycles only.)
    spec = {
        'dirt': ('Ground dirt', 0.97, 1.0, 0.5),
        'dry_grass': ('Ground dry grass', 0.95, 1.0, 0.5),
        'asphalt': ('Ground asphalt', 0.9, 1.0, 0.5),
        'concrete': ('Ground concrete', 0.88, 1.0, 0.5),
        'rock': ('Ground rock', 0.86, 1.0, 0.5),
    }
    mats = {}
    for key, (name, rough, ns, sp) in spec.items():
        mats[key] = C.pbr_material(name, base_color_tex=f'ground_{key}_basecolor.png', vertex_color='tint',
                                   normal_tex=f'ground_{key}_normal.png', normal_strength=ns, roughness=rough,
                                   specular=sp)
    mats['cover'] = C.pbr_material('Ground cover', base_color_tex=ATLAS_NAME, vertex_color='tint',
                                   alpha_clip=True, double_sided=True, roughness=0.85, specular=0.5)
    # v3: dry grass seen at grazing angles (field, neighbourhood ground, straw cards) took a
    # lavender Fresnel sheen of the sky that greyed it out. 'Specular IOR Level' exports as
    # KHR_materials_specular, so three.js matches.
    for key in ('dry_grass', 'cover'):
        C.set_specular_level(mats[key], GRASS_SPECULAR_LEVEL)
    return mats


# =============================================================================
#                              macro variation
# =============================================================================
# dry_grass sits lower (median 0.64, range ~0.41-0.77): beyond the grass_patch band a sward seen at a
# grazing angle is darker than the top-down texture (inter-blade shadowing). 0.64 is the level at which
# the bare dry_grass ground matches the grass_patch band and the photo's field (measured, photo light).
_TINT_PARAMS = {  # brightness amplitude, warm/cool amplitude, base level
    'dirt': (0.17, 0.07, 0.86),
    'dry_grass': (0.20, 0.10, 0.64),
    'asphalt': (0.26, 0.0, 0.86),   # v4: more patched and mottled (photo road std 5.2 vs v3 2.3)
    'concrete': (0.08, 0.02, 0.92),
    'rock': (0.10, 0.04, 0.90),
}


def macro_tint(key, x, y, seed=0):
    """World-space, non-repeating RGBA multipliers (<= 1) that break up texture tiling.

    Paint the result into the mesh's 'tint' colour attribute (POINT domain).
    """
    amp, warm_amp, base = _TINT_PARAMS[key]
    x = np.asarray(x, np.float64); y = np.asarray(y, np.float64)
    v = (0.45 * _fbm2(x / 1.7, y / 1.7, 3, seed + 1) + 0.35 * _fbm2(x / 6.5, y / 6.5, 3, seed + 2)
         + 0.35 * _fbm2(x / 23.0, y / 23.0, 3, seed + 3))
    if key == 'dry_grass':      # bleached / dark-patch mottling at 3-15 m, as on the photo's slopes
        v = v + 0.5 * np.tanh(2.2 * _fbm2(x / 5.0 + 13.0, y / 3.2 - 7.0, 3, seed + 5))
    warm = _fbm2(x / 9.0 + 41.0, y / 9.0 - 17.0, 3, seed + 4)
    b = base + amp * v
    rgb = np.stack([b * (1 + warm_amp * warm), b, b * (1 - 1.3 * warm_amp * warm)], -1)
    rgb = np.clip(rgb, 0.0, 1.0)
    return np.concatenate([rgb, np.ones(rgb.shape[:-1] + (1,))], -1).astype(np.float32)


def _set_tint(me, rgba):
    attr = me.color_attributes.get('tint') or me.color_attributes.new('tint', 'FLOAT_COLOR', 'POINT')
    attr.data.foreach_set('color', np.asarray(rgba, np.float32).ravel())
    me.color_attributes.active_color = attr
    try:
        me.color_attributes.render_color_index = me.color_attributes.active_color_index
    except Exception:
        pass


def prepare_ground_mesh(me, key, matrix_world=None, seed=0, tint=True):
    """Write world-scale 'UVMap' (world_xy / TILE_M[key]) and a macro 'tint' into mesh ``me``."""
    co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', co)
    co = co.reshape(-1, 3).astype(np.float64)
    if matrix_world is not None:
        M = np.array(matrix_world, np.float64)
        co = co @ M[:3, :3].T + M[:3, 3]
    vi = np.empty(len(me.loops), np.int32); me.loops.foreach_get('vertex_index', vi)
    uv = co[vi, :2] / TILE_M[key]
    layer = me.uv_layers.get('UVMap') or me.uv_layers.new(name='UVMap')
    layer.data.foreach_set('uv', uv.astype(np.float32).ravel())
    if tint:
        _set_tint(me, macro_tint(key, co[:, 0], co[:, 1], seed))
    else:
        _set_tint(me, np.ones((len(co), 4), np.float32))


# =============================================================================
#                             ground cover meshes
# =============================================================================
# density_per_m2: suggestion for the kind's primary habitat (float, instances per m^2);
# density_by_habitat: the same for every habitat. Densities assume GPU instancing.
# max_rotation_deg: plant cards bake their front faces toward -Y (the main camera);
# keep random Z rotation within +/- this angle (no mirroring). Measured in Cycles (scene-linear,
# preview sky): plants seen 60 deg off-axis are 6% darker, 90 deg 18%, from behind 66% darker.
COVER_KINDS = {
    'dry_grass_clump': {'variants': 4, 'height_range': (0.34, 0.75), 'habitat': 'any', 'density_per_m2': 0.12,
                        'density_by_habitat': {'lot': 0.12, 'roadside': 1.2, 'field': 0.5}, 'max_distance_m': 35,
                        'max_rotation_deg': 60, 'tris': (204, 228),
                        'note': 'wild oat / ripgut brome clumps; v1 short brome, v3 lodged. In the field use only '
                                'in the nearest band (<= 35 m) and let grass_patch carry the rest'},
    'foxtail_tuft': {'variants': 2, 'height_range': (0.22, 0.34), 'habitat': 'any', 'density_per_m2': 0.2,
                     'density_by_habitat': {'lot': 0.2, 'roadside': 1.0, 'field': 0.3}, 'max_distance_m': 30,
                     'max_rotation_deg': 60, 'tris': (104, 120)},
    'dead_weed_stalks': {'variants': 3, 'height_range': (0.75, 1.25), 'habitat': 'roadside', 'density_per_m2': 0.3,
                         'density_by_habitat': {'lot': 0.05, 'roadside': 0.3, 'field': 0.1}, 'max_distance_m': 120,
                         'max_rotation_deg': 60, 'tris': (56, 72),
                         'note': 'v0 tall black mustard, v1 fennel, v2 short mustard'},
    'thistle': {'variants': 2, 'height_range': (0.5, 0.7), 'habitat': 'lot', 'density_per_m2': 0.04,
                'density_by_habitat': {'lot': 0.04, 'roadside': 0.15, 'field': 0.06}, 'max_distance_m': 50,
                'max_rotation_deg': 60, 'tris': (34, 34)},
    'green_weed': {'variants': 3, 'height_range': (0.07, 0.35), 'habitat': 'lot', 'density_per_m2': 0.14,
                   'density_by_habitat': {'lot': 0.22, 'roadside': 0.4, 'field': 0.03}, 'max_distance_m': 45,
                   'max_rotation_deg': 60, 'tris': (44, 108),
                   'note': 'v0 lobed rosette, v1 bushy grey-green weed, v2 green grass tuft'},
    'grass_patch': {'variants': 3, 'height_range': (0.42, 0.68), 'habitat': 'field', 'density_per_m2': 2.2,
                    'density_by_habitat': {'lot': 0.0, 'roadside': 0.0, 'field': 2.2}, 'max_distance_m': 90,
                    'max_rotation_deg': 60, 'tris': (28, 36), 'diameter_m': (2.4, 3.6),
                    'note': 'cheap wide fans (2.4-3.6 m x ~1 m) of horizontally stretched cards with ragged tops '
                            'for the dry-grass field strip (22-90 m). Field only: the stretched blades smear '
                            'closer than ~18 m. Beyond ~90 m the dry_grass texture alone is enough'},
    'straw_litter': {'variants': 3, 'height_range': (0.02, 0.03), 'habitat': 'lot', 'density_per_m2': 0.8,
                     'density_by_habitat': {'lot': 0.8, 'roadside': 0.4, 'field': 0.0}, 'max_distance_m': 14,
                     'max_rotation_deg': 180, 'tris': (16, 28),
                     'note': 'near-flat cards of loose straw; only worth it within ~14 m of the camera'},
    'pebbles': {'variants': 3, 'height_range': (0.015, 0.035), 'habitat': 'lot', 'diameter_m': (0.3, 0.7),
                'density_per_m2': 0.3, 'density_by_habitat': {'lot': 0.3, 'roadside': 0.4, 'field': 0.05},
                'max_distance_m': 20, 'max_rotation_deg': 180, 'tris': (192, 288)},
    'rock': {'variants': 3, 'height_range': (0.08, 0.15), 'habitat': 'any', 'diameter_m': (0.2, 0.5),
             'density_per_m2': 0.01, 'density_by_habitat': {'lot': 0.01, 'roadside': 0.02, 'field': 0.01},
             'max_distance_m': 200, 'max_rotation_deg': 180, 'tris': (288, 288)},
    # v5: keep last (ground_cover's shared random stream must not see it: it is placed only by
    # placement.field_cover, with its own stream)
    'grass_short': {'variants': 2, 'height_range': (0.18, 0.34), 'habitat': 'field', 'density_per_m2': 1.7,
                    'density_by_habitat': {'lot': 0.0, 'roadside': 0.0, 'field': 1.7}, 'max_distance_m': 150,
                    'max_rotation_deg': 60, 'tris': (32, 36), 'field_layer': True,
                    'note': 'short, partly lodged dry grass (grazed / wind-flattened patches of the field): low '
                            'fans of patch cards leaning away from the camera'},
}

_VIEW = np.array([0.0, -1.0, 0.32]) / np.linalg.norm([0.0, -1.0, 0.32])   # toward the main camera
_UP = np.array([0.0, 0.0, 1.0])
_N_COMMON = np.array([0.0, -0.35, 1.0]) / np.linalg.norm([0.0, -0.35, 1.0])


class _MeshAcc:
    """Accumulates card / rock geometry plus per-vertex attributes."""

    def __init__(self):
        self.v, self.f, self.uv, self.n, self.tint = [], [], [], [], []
        self.bend, self.phase, self.famp, self.fphase = [], [], [], []
        self.nv = 0

    def add(self, verts, faces, uvs, normals, tint, bend, phase, famp, fphase):
        k = len(verts)
        self.v.append(verts); self.n.append(normals); self.tint.append(tint)
        self.f.extend([tuple(int(i) + self.nv for i in f) for f in faces]); self.uv.extend(uvs)
        for lst, val in ((self.bend, bend), (self.phase, phase), (self.famp, famp), (self.fphase, fphase)):
            lst.append(np.broadcast_to(np.asarray(val, np.float32), (k,)))
        self.nv += k

    def build(self, name, mat, height, wind=True, custom_normals=True):
        V = np.concatenate(self.v)
        me = C.mesh_from_arrays(name, V, self.f, uvs=np.asarray(self.uv, np.float32), materials=[mat])
        assert len(me.vertices) == len(V) and len(me.polygons) == len(self.f), 'mesh validate dropped data'
        if custom_normals:
            N = np.concatenate(self.n)
            me.normals_split_custom_set_from_vertices([tuple(x) for x in N])
        _set_tint(me, np.concatenate(self.tint))
        top = float(V[:, 2].max())
        if wind:
            # bend was authored against the nominal height; renormalise to the real top
            bend = np.concatenate(self.bend) * min((height / max(top, 1e-3)) ** 1.5, 1.6)
            C.set_wind(me, bend, np.concatenate(self.phase),
                       np.concatenate(self.famp), np.concatenate(self.fphase))
        me['height'] = top
        return me


def _card(acc, rng, sprite, base, lean_az, face_az, length, elev0, droop, nseg=3, mirror=None,
          plant_h=1.0, bend_amp=0.06, phase=0.0, flutter=0.01, tint_mul=1.0, k_face=0.4,
          base_g=0.70, base_h=None, hue_sd=0.03, stretch=1.0):
    """One bent alpha card showing ``sprite``; length = card height along its centre line.
    stretch widens the card (and the sprite with it): only for far cards, where blade width is sub-pixel."""
    u0, v0, u1, v1 = sprite_uv(sprite)
    _, _, _, _, wm, hm = ATLAS_LAYOUT[sprite]
    width = length * wm / hm * stretch
    t = np.linspace(0, 1, nseg + 1)
    el = elev0 - droop * t ** 1.5
    dl = length / nseg
    hdir = np.array([math.cos(lean_az), math.sin(lean_az), 0.0])
    side = np.array([math.cos(face_az + np.pi / 2), math.sin(face_az + np.pi / 2), 0.0])
    cs = [np.asarray(base, float)]
    tans = []
    for i in range(nseg):
        e = 0.5 * (el[i] + el[i + 1])
        d = math.cos(e) * hdir + math.sin(e) * _UP
        cs.append(cs[-1] + dl * d); tans.append(d)
    cs = np.array(cs); tans = np.array(tans + [tans[-1]])
    tans = 0.5 * (np.vstack([tans[:1], tans[:-1]]) + tans)
    nrm = np.cross(side, tans); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9
    if (nrm.mean(0) @ _VIEW) < 0:          # make the front face look at the main camera
        side = -side; nrm = -nrm
    if mirror is None:
        mirror = rng.random() < 0.5
    ua, ub = (u1, u0) if mirror else (u0, u1)
    L = cs - side * width / 2; R = cs + side * width / 2
    verts = np.empty((2 * (nseg + 1), 3)); verts[0::2] = L; verts[1::2] = R
    faces, uvs = [], []
    for i in range(nseg):
        a, b, c, d = 2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2
        faces.append((a, b, c, d))
        uvs += [(ua, v0 + t[i] * (v1 - v0)), (ub, v0 + t[i] * (v1 - v0)),
                (ub, v0 + t[i + 1] * (v1 - v0)), (ua, v0 + t[i + 1] * (v1 - v0))]
    n_soft = k_face * nrm + (1 - k_face) * _N_COMMON
    n_soft /= np.linalg.norm(n_soft, axis=1, keepdims=True)
    bad = np.sum(n_soft * nrm, 1) < 0.3            # keep the shading normal on the visible side
    if bad.any():
        fix = 0.6 * nrm[bad] + 0.4 * n_soft[bad]
        n_soft[bad] = fix / np.linalg.norm(fix, axis=1, keepdims=True)
    normals = np.repeat(n_soft, 2, 0)
    z = np.clip(verts[:, 2], 0, None)
    zr = np.clip(z / max(plant_h, 1e-3), 0, 1)
    tv = np.repeat(t, 2)
    hue = 1 + rng.normal(0, hue_sd, 3)
    g = base_g + (1 - base_g) * _smooth(0.0, min(0.25, 0.6 * plant_h) if base_h is None else base_h, z)
    tint = np.clip(np.outer(g, tint_mul * hue), 0, 1)
    tint = np.concatenate([tint, np.ones((len(tint), 1))], 1)
    acc.add(verts, faces, uvs, normals, tint,
            bend_amp * zr ** 1.5, phase, flutter * tv, rng.uniform(0, 2 * np.pi))


def _clump(acc, rng, specs, plant_h, bend_amp, phase, radius=0.05):
    """specs: list of dicts (sprite list, count, length range, elev range, droop range, nseg, kind)."""
    golden = np.pi * (3 - math.sqrt(5))
    k = 0
    for sp in specs:
        for i in range(sp['count']):
            az = k * golden + rng.normal(0, 0.3); k += 1
            r = radius * math.sqrt(rng.random())
            base = np.array([r * math.cos(az), r * math.sin(az), -0.015])
            lean = az + rng.normal(0, 0.4)
            face = lean if sp.get('face') == 'lean' else rng.uniform(0, np.pi)
            _card(acc, rng, rng.choice(sp['sprites']), base, lean, face, rng.uniform(*sp['length']),
                  rng.uniform(*sp['elev']), rng.uniform(*sp['droop']), nseg=sp.get('nseg', 3),
                  plant_h=plant_h, bend_amp=bend_amp, phase=phase + rng.normal(0, sp.get('phase_sd', 0.15)),
                  flutter=rng.uniform(*sp.get('flutter', (0.006, 0.014))),
                  tint_mul=rng.uniform(*sp.get('tint', (0.8, 0.98))), k_face=sp.get('k_face', 0.4))


OATS = ['oat0', 'oat1', 'oat2', 'oat3']
BROME = ['brome0', 'brome1', 'brome2']
LEAVES = [f'leaves{i}' for i in range(6)]
FOX = [f'foxtail{i}' for i in range(4)]


def _make_grass(rng, v, mat):
    acc = _MeshAcc()
    phase = rng.uniform(0, 2 * np.pi)
    if v == 0:      # tall wild oat
        h = 0.78
        specs = [dict(sprites=OATS, count=16, length=(0.5, 0.8), elev=(1.2, 1.5), droop=(0.05, 0.4), nseg=3),
                 dict(sprites=LEAVES, count=22, length=(0.18, 0.36), elev=(0.6, 1.3), droop=(0.4, 1.1), nseg=3, face='lean')]
    elif v == 1:    # short ripgut brome
        h = 0.38
        specs = [dict(sprites=BROME, count=14, length=(0.26, 0.42), elev=(1.0, 1.45), droop=(0.1, 0.6), nseg=3),
                 dict(sprites=LEAVES, count=20, length=(0.12, 0.25), elev=(0.5, 1.2), droop=(0.5, 1.2), nseg=3, face='lean')]
    elif v == 2:    # mixed
        h = 0.58
        specs = [dict(sprites=OATS, count=8, length=(0.42, 0.6), elev=(1.15, 1.5), droop=(0.05, 0.45), nseg=3),
                 dict(sprites=BROME, count=8, length=(0.32, 0.5), elev=(1.05, 1.45), droop=(0.1, 0.6), nseg=3),
                 dict(sprites=LEAVES, count=22, length=(0.15, 0.32), elev=(0.5, 1.2), droop=(0.5, 1.1), nseg=3, face='lean')]
    else:           # lodged, wind-flattened
        h = 0.40
        specs = [dict(sprites=OATS + BROME, count=14, length=(0.45, 0.7), elev=(0.5, 0.95), droop=(0.3, 0.7), nseg=3, face='lean'),
                 dict(sprites=LEAVES, count=22, length=(0.15, 0.3), elev=(0.3, 0.8), droop=(0.4, 1.0), nseg=3, face='lean')]
    bend = 0.03 + 0.09 * h
    _clump(acc, rng, specs, h, bend, phase, radius=0.08)
    me = acc.build(f'Cover|dry_grass_clump|v{v}', mat, h)
    return me


def _make_foxtail(rng, v, mat):
    acc = _MeshAcc(); phase = rng.uniform(0, 2 * np.pi)
    h = (0.3, 0.38)[v]
    specs = [dict(sprites=FOX, count=(16, 20)[v], length=(0.18, h), elev=(0.95, 1.45), droop=(0.1, 0.6), nseg=2),
             dict(sprites=LEAVES, count=10, length=(0.08, 0.18), elev=(0.4, 1.0), droop=(0.4, 1.0), nseg=2, face='lean')]
    _clump(acc, rng, specs, h, 0.03 + 0.08 * h, phase, radius=0.06)
    return acc.build(f'Cover|foxtail_tuft|v{v}', mat, h)


def _make_litter(rng, v, mat):
    """Loose straw lying on the ground: near-flat, slightly arched cards (adds parallax up close)."""
    acc = _MeshAcc()
    for c in range((5, 7, 4)[v]):
        az = rng.uniform(0, 2 * np.pi)
        r = rng.uniform(0, 0.2)
        base = np.array([r * math.cos(az), r * math.sin(az), rng.uniform(0.002, 0.008)])
        lean = rng.uniform(0, 2 * np.pi)
        # lies almost flat (<= ~1.5 cm high): raised mats cast sky-occlusion shadows that read as holes;
        # no base darkening (the card is all 'base'), tone a little under the texture's straw
        _card(acc, rng, f'litter{rng.integers(0, 2)}', base, lean, lean, rng.uniform(0.22, 0.34),
              rng.uniform(0.02, 0.10), rng.uniform(0.04, 0.16), nseg=2, plant_h=0.04, bend_amp=0.004,
              phase=rng.uniform(0, 6.28), flutter=0.003, tint_mul=rng.uniform(0.80, 0.95), k_face=0.5,
              base_g=1.0)
    return acc.build(f'Cover|straw_litter|v{v}', mat, 0.04)


def _make_stalks(rng, v, mat):
    acc = _MeshAcc()
    if v == 0:
        sprites, nst, hr = ['mustard0', 'mustard1'], 2, (1.15, 1.45)
    elif v == 1:
        sprites, nst, hr = ['fennel0'], 3, (1.1, 1.4)
    else:
        sprites, nst, hr = ['mustard0', 'mustard1'], 3, (0.6, 0.8)
    hmax = hr[1]
    for s in range(nst):
        ph = rng.uniform(0, 2 * np.pi)
        a = rng.uniform(0, 2 * np.pi); r = rng.uniform(0.0, 0.12)
        base = np.array([r * math.cos(a), r * math.sin(a), -0.02])
        L = rng.uniform(*hr)
        lean = rng.uniform(0, 2 * np.pi); el = math.radians(rng.uniform(80, 88))
        f0 = rng.uniform(0, np.pi)
        for c in range(2):
            _card(acc, rng, sprites[(s + c) % len(sprites)], base, lean, f0 + c * np.pi / 2, L, el,
                  rng.uniform(0.0, 0.12), nseg=4, plant_h=hmax, bend_amp=0.05 + 0.05 * L, phase=ph,
                  flutter=rng.uniform(0.006, 0.012), tint_mul=rng.uniform(0.85, 1.0), k_face=0.35)
    # dry basal leaves
    _clump(acc, rng, [dict(sprites=LEAVES, count=6, length=(0.12, 0.22), elev=(0.3, 0.9), droop=(0.4, 1.0),
                           nseg=2, face='lean')], hmax, 0.02, rng.uniform(0, 6.28), radius=0.1)
    return acc.build(f'Cover|dead_weed_stalks|v{v}', mat, hmax)


def _make_thistle(rng, v, mat):
    acc = _MeshAcc(); ph = rng.uniform(0, 2 * np.pi)
    h = (0.55, 0.75)[v]
    f0 = rng.uniform(0, np.pi)
    for c in range(3):
        _card(acc, rng, f'thistle{(c + v) % 2}', np.array([rng.normal(0, 0.02), rng.normal(0, 0.02), -0.01]),
              rng.uniform(0, 6.28), f0 + c * np.pi / 3, h * rng.uniform(0.85, 1.0), math.radians(rng.uniform(80, 88)),
              0.05, nseg=3, plant_h=h, bend_amp=0.04 + 0.05 * h, phase=ph, flutter=0.006, k_face=0.35)
    _clump(acc, rng, [dict(sprites=['gleaf0', 'gleaf1'], count=4, length=(0.1, 0.16), elev=(0.15, 0.4),
                           droop=(0.1, 0.3), nseg=2, face='lean')], h, 0.01, ph, radius=0.03)
    me = acc.build(f'Cover|thistle|v{v}', mat, h)
    return me


def _make_green(rng, v, mat):
    acc = _MeshAcc(); ph = rng.uniform(0, 2 * np.pi)
    if v == 0:      # lobed rosette, flat
        h = 0.12
        specs = [dict(sprites=['gleaf0', 'gleaf1', 'gleaf2', 'gleaf3'], count=11, length=(0.14, 0.26), elev=(0.2, 0.55),
                      droop=(0.2, 0.5), nseg=2, face='lean', k_face=0.3)]
    elif v == 1:    # bushy grey-green
        h = 0.42
        specs = [dict(sprites=['sprig0', 'sprig1'], count=12, length=(0.26, 0.42), elev=(0.95, 1.45), droop=(0.1, 0.5), nseg=3),
                 dict(sprites=['gleaf2', 'gleaf3'], count=4, length=(0.12, 0.2), elev=(0.25, 0.6), droop=(0.2, 0.5), nseg=2, face='lean')]
    else:           # green grass tuft
        h = 0.26
        specs = [dict(sprites=['ggrass0', 'ggrass1'], count=18, length=(0.15, 0.3),
                      elev=(0.8, 1.4), droop=(0.3, 0.9), nseg=3, face='lean')]
    _clump(acc, rng, specs, h, 0.02 + 0.07 * h, ph, radius=0.05)
    me = acc.build(f'Cover|green_weed|v{v}', mat, h)
    return me


# v5 polish: the field's straw cards carry a narrower spread of tones within each clump. The web's
# 8-bit vertex colours cap a clump at its brightest card (build_scene.build_cover), so a wide spread
# only darkened the capped clumps' other cards (photo: the bank's face L81 vs render 71)
PATCH_CARD_SPREAD, PATCH_BASE_G = (0.93, 1.03), 0.90     # v5: (0.88, 1.04), 0.86
SHORT_CARD_SPREAD, SHORT_BASE_G = (0.95, 1.04), 0.94     # v5: (0.90, 1.05), 0.90


def _make_patch(rng, v, mat):
    """Loose, wide fan of dry-grass cards for the field strip: irregular footprint (~1-1.3 m),
    mixed card heights and tones, only a faint base darkening (the sprite carries its own),
    so that neighbouring patches merge into a continuous sward instead of a row of hedges."""
    acc = _MeshAcc(); ph = rng.uniform(0, 2 * np.pi)
    h = (0.64, 0.74, 0.54)[v]       # wild oat / brome sward, 0.5-0.75 m like the photo's field
    n = (8, 9, 7)[v]
    # A dense sward seen at a grazing angle is darker than its blades (inter-blade shadowing that
    # sparse cards do not reproduce), so the patch tone carries that occlusion: ~0.75.
    # value and warmth calibrated on the photo's field strip (102/74/57 sRGB under the photo light)
    tone = rng.uniform(0.44, 0.66) * (1.0, 1.06, 0.9)[v] * np.array([1.0, 0.96, 0.90])
    for c in range(n):
        # cards mostly face the camera (+/-50 deg): edge-on cards of a far patch only add aliasing
        a = -np.pi / 2 + rng.uniform(-0.9, 0.9)       # face_az is the card normal's azimuth
        off = rng.normal(0, 0.38, 2) * np.array([1.4, 0.7])
        # sink outer cards deeper: on 1-in-10 field slopes a 3 m patch's ends would otherwise float
        _card(acc, rng, f'patch{rng.integers(0, 2)}', np.array([off[0], off[1], -0.04 - 0.05 * abs(off[0])]), a + np.pi / 2, a,
              h * rng.uniform(0.62, 1.0), math.radians(rng.uniform(74, 88)), 0.12, nseg=2, plant_h=h,
              bend_amp=0.06, phase=ph + rng.normal(0, 0.3), flutter=0.008, k_face=0.3,
              tint_mul=tone * rng.uniform(*PATCH_CARD_SPREAD), base_g=PATCH_BASE_G, base_h=0.12, hue_sd=0.035,
              stretch=rng.uniform(1.7, 2.2))
    return acc.build(f'Cover|grass_patch|v{v}', mat, h)


def _make_short(rng, v, mat):
    """Short, partly lodged dry grass (v5, field only): a low fan of the patch cards leaning back,
    away from the main camera, 0.2-0.35 m high, so grazed / flattened patches of the field read
    as smooth, low sward between the standing stands (and let the soil show in places)."""
    acc = _MeshAcc(); ph = rng.uniform(0, 2 * np.pi)
    h = (0.30, 0.36)[v]
    n = (8, 9)[v]
    tone = rng.uniform(0.50, 0.58) * np.array([1.0, 0.95, 0.88])
    for c in range(n):
        a = -np.pi / 2 + rng.uniform(-0.7, 0.7)          # card normal toward the camera (+-40 deg)
        off = rng.normal(0, 0.42, 2) * np.array([1.5, 0.8])
        lean = np.pi / 2 + rng.uniform(-0.6, 0.6)        # leaning back (+Y)
        _card(acc, rng, f'patch{rng.integers(0, 2)}', np.array([off[0], off[1], -0.03 - 0.05 * abs(off[0])]), lean, a,
              rng.uniform(0.38, 0.55), rng.uniform(0.5, 0.95), 0.25, nseg=2, plant_h=h, bend_amp=0.03,
              phase=ph + rng.normal(0, 0.3), flutter=0.006, k_face=0.25, tint_mul=tone * rng.uniform(*SHORT_CARD_SPREAD),
              base_g=SHORT_BASE_G, base_h=0.08, hue_sd=0.035, stretch=rng.uniform(1.8, 2.4))
    return acc.build(f'Cover|grass_short|v{v}', mat, h)


def _sphere_dirs(n_az, n_el, el_min):
    els = np.linspace(el_min, np.pi / 2, n_el + 1)[:-1]
    dirs = []
    for e in els:
        for i in range(n_az):
            a = 2 * np.pi * (i + 0.5 * (len(dirs) // n_az % 2)) / n_az
            dirs.append((math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)))
    dirs.append((0, 0, 1))
    return np.array(dirs), els


def _rock_geometry(rng, size, flat, n_az=16, n_ring=7, cuts=8, el_min=-0.55, cut_d=(0.55, 0.86)):
    D, els = _sphere_dirs(n_az, n_ring, el_min)
    waves = rng.normal(0, 1, (6, 3)); wph = rng.uniform(0, 6.28, 6)
    noise = sum(np.sin(D @ (w * f) + p) / f for w, p, f in zip(waves, wph, (1.3, 1.7, 2.3, 3.1, 4.3, 5.9)))
    r = 1 + 0.07 * noise
    for _ in range(cuts):
        nrm = rng.normal(0, 1, 3); nrm[2] = abs(nrm[2]) * 0.6 + 0.2 if rng.random() < 0.7 else nrm[2]
        nrm /= np.linalg.norm(nrm)
        d = rng.uniform(*cut_d)
        dot = D @ nrm
        r = np.where(dot > 1e-3, np.minimum(r, d / np.maximum(dot, 1e-3)), r)
    P = D * r[:, None]
    P *= np.array([size, size * rng.uniform(0.7, 0.95), size * flat])
    faces = []
    for k in range(n_ring - 1):
        for i in range(n_az):
            a = k * n_az + i; b = k * n_az + (i + 1) % n_az
            c = (k + 1) * n_az + (i + 1) % n_az; d = (k + 1) * n_az + i
            faces.append((a, b, c)); faces.append((a, c, d))
    top = len(P) - 1
    last = (n_ring - 1) * n_az
    for i in range(n_az):
        faces.append((last + i, last + (i + 1) % n_az, top))
    bottom = len(P); P = np.vstack([P, P[:n_az].mean(0)])
    for i in range(n_az):
        faces.append(((i + 1) % n_az, i, bottom))
    return P, faces


def _box_uv(P, faces, scale, off):
    uvs = []
    for f in faces:
        a, b, c = P[f[0]], P[f[1]], P[f[2]]
        n = np.abs(np.cross(b - a, c - a))
        ax = int(np.argmax(n))
        keep = [i for i in range(3) if i != ax]
        for vi in f:
            uvs.append(tuple(P[vi, keep] / scale + off))
    return uvs


def _stone_tint(rng, P, height, base_mul):
    z = P[:, 2]
    g = 0.55 + 0.45 * _smooth(-0.02, max(0.25 * height, 0.01), z)
    soil = np.array([0.80, 0.62, 0.46])
    col = base_mul[None, :] * (g[:, None] + (1 - g[:, None]) * soil[None, :]) * (1 + rng.normal(0, 0.03, (len(z), 1)))
    col = np.clip(col, 0, 1)
    return np.concatenate([col, np.ones((len(z), 1))], 1)


# warm decomposed-granite / sandstone tones like the photo's lot gravel, plus a dark and a grey stone
STONE_TINTS = np.array([[0.95, 0.86, 0.74], [0.85, 0.74, 0.60], [0.52, 0.50, 0.48], [0.82, 0.64, 0.50],
                        [0.80, 0.76, 0.70], [1.00, 0.92, 0.80]])


def _make_rock(rng, v, mat):
    size, flat, cuts = ((0.28, 0.6, 15), (0.24, 0.42, 16), (0.13, 0.75, 16))[v]
    P, faces = _rock_geometry(rng, size, flat, n_az=18, n_ring=8, cuts=cuts, cut_d=(0.5, 0.82))
    zmin = P[:, 2].min(); ztop = P[:, 2].max()
    sink = 0.3 * (ztop - zmin)
    P[:, 2] -= zmin + sink
    acc = _MeshAcc()
    height = float(P[:, 2].max())
    uvs = _box_uv(P, faces, TILE_M['rock'], rng.uniform(0, 1, 2))
    acc.add(P, faces, uvs, np.zeros_like(P), _stone_tint(rng, P, height, STONE_TINTS[rng.integers(0, 2)]), 0, 0, 0, 0)
    me = acc.build(f'Cover|rock|v{v}', mat, height, wind=False, custom_normals=False)
    me.polygons.foreach_set('use_smooth', np.ones(len(me.polygons), bool))
    me.set_sharp_from_angle(angle=math.radians(24))
    return me


def _octa_sphere():
    V = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)
    F = [(0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4), (2, 0, 5), (1, 2, 5), (3, 1, 5), (0, 3, 5)]
    verts = list(V); mid = {}

    def m(a, b):
        k = (min(a, b), max(a, b))
        if k not in mid:
            p = (verts[a] + verts[b]) / 2; verts.append(p / np.linalg.norm(p)); mid[k] = len(verts) - 1
        return mid[k]
    out = []
    for a, b, c in F:
        ab, bc, ca = m(a, b), m(b, c), m(c, a)
        out += [(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)]
    return np.array(verts), out


def _make_pebbles(rng, v, mat):
    count, rr, spread = ((6, (0.015, 0.035), 0.18), (9, (0.01, 0.028), 0.28), (6, (0.015, 0.045), 0.22))[v]
    acc = _MeshAcc()
    S, F = _octa_sphere()
    hmax = 0.0
    for i in range(count):
        r = rng.uniform(*rr)
        P = S * np.array([r, r * rng.uniform(0.6, 0.95), r * rng.uniform(0.55, 0.85)])
        P *= (1 + rng.normal(0, 0.15, (len(P), 1)))        # angular gravel, not pills
        a = rng.uniform(0, 2 * np.pi)
        Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
        P = P @ Rz.T
        pos = rng.normal(0, spread / 2.5, 2)
        P[:, :2] += pos
        P[:, 2] -= P[:, 2].min() + rng.uniform(0.3, 0.5) * (P[:, 2].max() - P[:, 2].min())
        hmax = max(hmax, P[:, 2].max())
        uvs = _box_uv(P, F, TILE_M['rock'], rng.uniform(0, 1, 2))
        acc.add(P, F, uvs, np.zeros_like(P), _stone_tint(rng, P, r, STONE_TINTS[rng.integers(0, len(STONE_TINTS))]),
                0, 0, 0, 0)
    me = acc.build(f'Cover|pebbles|v{v}', mat, hmax, wind=False, custom_normals=False)
    me.polygons.foreach_set('use_smooth', np.ones(len(me.polygons), bool))
    me.set_sharp_from_angle(angle=math.radians(32))
    return me


_BUILDERS = {'dry_grass_clump': _make_grass, 'foxtail_tuft': _make_foxtail, 'dead_weed_stalks': _make_stalks,
             'thistle': _make_thistle, 'green_weed': _make_green, 'grass_patch': _make_patch,
             'straw_litter': _make_litter, 'grass_short': _make_short,
             'pebbles': _make_pebbles, 'rock': _make_rock}


def build_cover_library(seed=0, materials=None) -> dict:
    """Build every ground-cover mesh. Returns {(kind, variant): bpy.types.Mesh} named 'Cover|kind|vN'.

    Plants use material 'Ground cover' (atlas, alpha clip, double sided); rocks and
    pebbles use 'Ground rock' (UVs box-projected at TILE_M['rock']). Origin at the
    base, Z up, real size, mesh['height'] in metres, 'tint' FLOAT_COLOR attribute,
    wind attributes on plants only.
    """
    mats = materials or build_ground_materials()
    lib = {}
    for kind, info in COVER_KINDS.items():
        for v in range(info['variants']):
            name = f'Cover|{kind}|v{v}'
            old = bpy.data.meshes.get(name)
            if old is not None:
                old.name = name + '.old'
            rng = np.random.default_rng([seed, v, sum(map(ord, kind))])
            mat = mats['rock'] if kind in ('rock', 'pebbles') else mats['cover']
            lib[(kind, v)] = _BUILDERS[kind](rng, v, mat)
            if old is not None and old.users == 0:
                bpy.data.meshes.remove(old)
    return lib


# =============================================================================
#                                  previews
# =============================================================================
ROAD_Y0, ROAD_Y1, ROAD_Z = 13.0, 22.0, -0.45


def _preview_z(x, y):
    """Height field of the preview set: lot, curb drop, crowned road, rising field."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    lot = 0.05 * _fbm2(x / 3.0, y / 3.0, 3, 9) + 0.015 * _fbm2(x / 0.8, y / 0.8, 2, 10)
    lot = lot - 0.3 * _smooth(10.8, 12.7, y)
    yc = 0.5 * (ROAD_Y0 + ROAD_Y1)
    road = ROAD_Z + 0.07 * (1 - ((y - yc) / 4.5) ** 2)
    field = (ROAD_Z + 0.15 + (y - 22.2) * 0.11 + 0.15 * _fbm2(x / 6, y / 6, 3, 11)
             + 0.0009 * (y - 22.2) ** 2 + 0.22 * np.clip(y - 46, 0, None) + 3.0 * _fbm2(x / 40, y / 40, 3, 12) * _smooth(40, 70, y))
    return np.where(y < 12.75, lot, np.where(y < 22.25, road, field))


def _grid(name, xs, ys, key, mat, zfun, tint=True, uvfun=None):
    X, Y = np.meshgrid(xs, ys)
    Z = zfun(X, Y)
    V = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    nx = len(xs)
    faces = []
    for j in range(len(ys) - 1):
        for i in range(nx - 1):
            a = j * nx + i
            faces.append((a, a + 1, a + nx + 1, a + nx))
    me = C.mesh_from_arrays(name, V, faces, materials=[mat])
    prepare_ground_mesh(me, key, tint=tint)
    return me


def _curb(name, x0, x1, y_face, facing, mat, z_top, z_road):
    """Concrete curb + gutter strip running along X. facing=+1: road on +Y side."""
    w_top, gut = 0.15, 0.30
    prof = [(-0.25 * facing, z_top + 0.0), (0.0, z_top + 0.0), (0.02 * facing, z_top - 0.02),
            (0.04 * facing, z_road + 0.0), (gut * facing, z_road + 0.0 + 0.012)]
    prof = [(-0.25 * facing - w_top * 0 + 0.0, z_top)] + prof[1:]
    xs = np.arange(x0, x1 + 1e-6, 1.0)
    V, faces, uvs = [], [], []
    P = np.array(prof)
    seg = np.hypot(*np.diff(P, axis=0).T); vcum = np.concatenate([[0], np.cumsum(seg)])
    npf = len(P)
    for x in xs:
        for (yy, zz) in P:
            V.append((x, y_face + yy, zz))
    for i in range(len(xs) - 1):
        for k in range(npf - 1):
            a = i * npf + k
            f = (a, a + npf, a + npf + 1, a + 1) if facing > 0 else (a, a + 1, a + npf + 1, a + npf)
            faces.append(f)
            T = TILE_M['concrete']
            if facing > 0:
                uvs += [(xs[i] / T, vcum[k] / T), (xs[i + 1] / T, vcum[k] / T), (xs[i + 1] / T, vcum[k + 1] / T), (xs[i] / T, vcum[k + 1] / T)]
            else:
                uvs += [(xs[i] / T, vcum[k] / T), (xs[i] / T, vcum[k + 1] / T), (xs[i + 1] / T, vcum[k + 1] / T), (xs[i + 1] / T, vcum[k] / T)]
    me = C.mesh_from_arrays(name, np.array(V), faces, uvs=np.array(uvs), materials=[mat])
    co = np.array(V)
    _set_tint(me, macro_tint('concrete', co[:, 0], co[:, 1]))
    return me


def scatter_preview(lib, col, rng, kind, region, density, zfun, mask=None, scale=(0.8, 1.2), rot_sd=0.6,
                    max_count=6000, thin=None, face_camera=False):
    """Scatter linked duplicates of library meshes (kind, any variant) inside region=(x0,x1,y0,y1).

    mask(x, y) clusters points (candidates are drawn twice over and kept with probability mask);
    thin(x, y) removes points with probability 1 - thin (true thinning, lowers the density).
    face_camera: yaw toward the origin plus uniform +/- max_rotation_deg, like placement.ground_cover.
    """
    x0, x1, y0, y1 = region
    n = min(int(rng.poisson(density * (x1 - x0) * (y1 - y0))), max_count)
    xs = rng.uniform(x0, x1, n * 2); ys = rng.uniform(y0, y1, n * 2)
    if mask is not None:
        keep = rng.random(len(xs)) < mask(xs, ys)
        xs, ys = xs[keep], ys[keep]
    xs, ys = xs[:n], ys[:n]
    if thin is not None:
        keep = rng.random(len(xs)) < thin(xs, ys)
        xs, ys = xs[keep], ys[keep]
    zs = zfun(xs, ys)
    nvar = COVER_KINDS[kind]['variants']
    lim = math.radians(COVER_KINDS[kind].get('max_rotation_deg', 180))
    objs = []
    for x, y, z in zip(xs, ys, zs):
        v = int(rng.integers(0, nvar))
        s = rng.uniform(*scale)
        if lim >= math.pi:
            rz = rng.uniform(0, 6.28)
        elif face_camera:
            rz = -math.atan2(x, y) + rng.uniform(-lim, lim)
        else:
            rz = float(np.clip(rng.normal(0, rot_sd), -lim, lim))
        ob = C.object_from_mesh(f'{kind}', lib[(kind, v)], col, location=(x, y, z), rotation_z=rz, scale=s)
        objs.append(ob)
    return objs


def _ship_thin(kind, info):
    """Distance thinning used by placement.ground_cover (kept in sync by hand): everything within
    7.5 m, then (7.5/r)^1.7; grass_patch (22/r)^1.5; nothing beyond max_distance_m (cap 70 m)."""
    rmax = min(float(info.get('max_distance_m', 60)), 70.0)
    cheap = kind == 'grass_patch'

    def thin(x, y):
        r = np.maximum(np.hypot(x, y), 1e-3)
        k = np.minimum(1.0, (22.0 / r) ** 1.5) if cheap else np.minimum(1.0, (7.5 / r) ** 1.7)
        return np.where(r <= rmax, k, 0.0)
    return thin


PREVIEW_ZONES = {   # preview set regions per habitat (road 13-22 m, field cover ends at 46 m like placement)
    'lot': [(-24, 24, -2.0, 10.8)],
    'roadside': [(-24, 24, 10.8, 12.6), (-24, 24, 22.35, 24.85)],
    'field': [(-34, 34, 24.85, 46.0)],
}


def build_preview_set(lib, mats, seed=5, tint=True, cover=True):
    """Lot / road / field preview set. Cover is scattered with COVER_KINDS densities and the same
    distance thinning, scale and yaw rules as placement.ground_cover, so it shows what ships."""
    col = C.collection('GroundPreview')
    xs = np.arange(-24, 24.01, 0.25)
    lot = _grid('PreviewLot', xs, np.arange(-4, 12.76, 0.25), 'dirt', mats['dirt'], _preview_z, tint)
    C.object_from_mesh('PreviewLot', lot, col)
    road = _grid('PreviewRoad', np.arange(-24, 24.01, 0.5), np.arange(13.05, 21.96, 0.25), 'asphalt',
                 mats['asphalt'], _preview_z, tint)
    C.object_from_mesh('PreviewRoad', road, col)
    fys = np.concatenate([np.arange(22.3, 46, 0.5), np.arange(46, 160, 2.0)])
    field = _grid('PreviewField', np.arange(-60, 60.01, 1.0), fys, 'dry_grass', mats['dry_grass'], _preview_z, tint)
    C.object_from_mesh('PreviewField', field, col)
    zt = float(_preview_z(0, 12.7)); zr = ROAD_Z
    C.object_from_mesh('PreviewCurbNear', _curb('PreviewCurbNear', -24, 24, 12.75, 1, mats['concrete'], zt, zr), col)
    C.object_from_mesh('PreviewCurbFar', _curb('PreviewCurbFar', -24, 24, 22.25, -1, mats['concrete'],
                                               float(_preview_z(0, 22.3)) + 0.05, zr), col)
    if not cover:
        return col
    rng = np.random.default_rng(seed)
    zf = lambda x, y: _preview_z(x, y) - 0.01
    for kind, info in COVER_KINDS.items():
        thin = _ship_thin(kind, info)
        for zone, regions in PREVIEW_ZONES.items():
            d = float(info['density_by_habitat'].get(zone, 0.0))
            for reg in regions:
                if d > 0:
                    scatter_preview(lib, col, rng, kind, reg, d, zf, thin=thin, face_camera=True,
                                    max_count=12000)
    return col


def _closeup_set(lib, mats, origin):
    """A few hand-placed plants for the 1.5 m close-up preview."""
    col = C.collection('GroundCloseup')
    ox, oy = origin
    zf = lambda x, y: float(_preview_z(x, y)) - 0.01
    items = [('green_weed', 1, (0.25, 1.35), 0.4, 1.0), ('foxtail_tuft', 0, (-0.35, 1.6), 0.2, 1.0),
             ('pebbles', 1, (0.05, 1.05), 0, 1.0), ('dry_grass_clump', 1, (-0.05, 2.1), -0.3, 1.0),
             ('green_weed', 0, (-0.45, 1.05), 0, 1.0), ('rock', 2, (0.55, 1.9), 0.7, 0.8),
             ('pebbles', 2, (-0.2, 1.5), 1.0, 1.0)]
    for kind, v, (dx, dy), rz, s in items:
        C.object_from_mesh(kind, lib[(kind, v)], col, location=(ox + dx, oy + dy, zf(ox + dx, oy + dy)), rotation_z=rz, scale=s)
    return col


def _tiling_set(mats, tint, x_off):
    col = C.collection(f'GroundTiling{"T" if tint else "R"}')
    flat = lambda x, y: np.zeros_like(np.asarray(x, float))
    for key, x0 in (('dirt', -60), ('dry_grass', 0)):
        xs = np.arange(x0, x0 + 60.01, 1.0) + x_off
        me = _grid(f'Tile_{key}_{tint}', xs, np.arange(960, 1100.01, 1.0), key, mats[key], flat, tint)
        C.object_from_mesh(f'Tile_{key}', me, col)
    return col


def _hide_all_but(cols):
    for c in bpy.context.scene.collection.children:
        c.hide_render = c.name not in cols


# World light that makes the preview sky reproduce the photo's ground: Background strength and an
# RGB gain on the sky colour, found by matching the rendered lot (122/89/76 sRGB) and asphalt hue
# (G/R 0.91, B/R 1.06) of the photo with Khronos PBR Neutral on. The common preview sky (and the
# real sky, which has nearly the same colours) at strength 1 renders the ground crimson and ~3x
# too dark, because PBR Neutral's toe saturates dark values. The visible sky is not changed by this
# when the sky is a separate unlit dome.
PHOTO_MATCH_LIGHT = {'strength': 4.16, 'gain': (0.524, 1.0, 0.667)}


def apply_preview_light(strength, gain):
    """Multiply the current world's sky colour by ``gain`` and set the Background strength."""
    nt = bpy.context.scene.world.node_tree
    bg = next(n for n in nt.nodes if n.type == 'BACKGROUND')
    mix = nt.nodes.get('Ground light gain')
    if mix is None:
        src = bg.inputs['Color'].links[0].from_socket if bg.inputs['Color'].links else None
        mix = nt.nodes.new('ShaderNodeMix'); mix.name = mix.label = 'Ground light gain'
        mix.data_type = 'RGBA'; mix.blend_type = 'MULTIPLY'
        mix.inputs['Factor'].default_value = 1.0
        if src is not None:
            nt.links.new(src, mix.inputs[6])
        nt.links.new(mix.outputs[2], bg.inputs['Color'])
    mix.inputs[7].default_value = (*gain, 1.0)
    bg.inputs['Strength'].default_value = strength


def render_previews(outdir, only=None, samples=64, cover=True, photo_light=False):
    """Render previews a-d into ``outdir``. photo_light=True lights the preview sky with
    PHOTO_MATCH_LIGHT and adds '_photolight' to the file names."""
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    C.reset_scene()
    t0 = time.time()
    mats = build_ground_materials()
    lib = build_cover_library(0, mats)
    print(f'[ground] materials+library {time.time() - t0:.1f}s', flush=True)
    C.setup_preview_world()
    if photo_light:
        apply_preview_light(PHOTO_MATCH_LIGHT['strength'], PHOTO_MATCH_LIGHT['gain'])
    build_preview_set(lib, mats, cover=cover)
    _closeup_set(lib, mats, (-15.0, 0.0))
    _tiling_set(mats, False, -1000)
    _tiling_set(mats, True, 1000)
    print(f'[ground] objects: {len(bpy.data.objects)}', flush=True)
    sfx = '_photolight' if photo_light else ''
    paths = []
    want = (lambda k: only is None or k in only)
    if want('a'):
        _hide_all_but({'GroundPreview'})
        p = math.radians(8)
        paths.append(C.render_preview(outdir / f'ground_a_lot{sfx}.png', camera_location=(0, 0, 1.5),
                                      target=(0, 10, 1.5 - 10 * math.tan(p)), lens=35, samples=samples))
    if want('b'):
        _hide_all_but({'GroundPreview'})
        p = math.radians(-3.5)
        paths.append(C.render_preview(outdir / f'ground_b_road{sfx}.png', camera_location=(1.0, 0, 1.55),
                                      target=(1.0, 10, 1.55 - 10 * math.tan(p)), lens=26, resolution=(768, 1024),
                                      samples=samples))
    if want('c'):
        _hide_all_but({'GroundPreview', 'GroundCloseup'})
        paths.append(C.render_preview(outdir / f'ground_c_closeup{sfx}.png', camera_location=(-15.0, 0.0, 1.25),
                                      target=(-15.0, 1.45, 0.05), lens=35, samples=samples))
    if want('d'):
        _hide_all_but({'GroundTilingR'})
        paths.append(C.render_preview(outdir / f'ground_d_tiling_raw{sfx}.png', camera_location=(-1000, 968, 9.0),
                                      target=(-1000, 1000, 0.0), lens=35, samples=samples))
        _hide_all_but({'GroundTilingT'})
        paths.append(C.render_preview(outdir / f'ground_d_tiling_tint{sfx}.png', camera_location=(1000, 968, 9.0),
                                      target=(1000, 1000, 0.0), lens=35, samples=samples))
    _hide_all_but({c.name for c in bpy.context.scene.collection.children})
    return paths


def report_budgets(lib):
    return {f'{k}|v{v}': C.triangle_count(me) for (k, v), me in sorted(lib.items())}


def _main(argv):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--preview', default=None)
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--only', default=None)
    ap.add_argument('--samples', type=int, default=64)
    ap.add_argument('--textures-only', action='store_true')
    ap.add_argument('--save-blend', default=None)
    ap.add_argument('--photo-light', action='store_true', help='light previews with PHOTO_MATCH_LIGHT')
    a = ap.parse_args(argv)
    t0 = time.time()
    info = ensure_textures(a.force)
    print(f'[ground] textures ready in {time.time() - t0:.1f}s', flush=True)
    if a.textures_only:
        return
    if a.preview:
        render_previews(a.preview, None if a.only is None else set(a.only.split(',')), a.samples,
                        photo_light=a.photo_light)
    else:
        C.reset_scene()
        mats = build_ground_materials()
        lib = build_cover_library(0, mats)
        print(json.dumps(report_budgets(lib), indent=1))
    if a.save_blend:
        bpy.ops.wm.save_as_mainfile(filepath=a.save_blend)
    print(f'[ground] done in {time.time() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    _main(sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else [])
