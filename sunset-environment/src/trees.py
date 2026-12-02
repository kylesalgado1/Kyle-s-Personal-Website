"""Procedural California suburban / hillside trees and shrubs.

Branching skeletons (recursive, envelope-pruned) -> tapered tube wood with
analytic normals + alpha-clipped leaf-cluster cards whose custom normals are
blended toward the crown and lobe centres, so the canopy shades like a volume
under dusk skylight (in Cycles and in three.js).

Two shared materials only:
    'Bark'     textures/tree_bark.png + tree_bark_normal.png (tiling, world-scale UVs)
    'Foliage'  textures/tree_foliage_atlas.png (2048 RGBA, binary alpha, MASK)
Both multiply the FLOAT_COLOR POINT attribute 'tint'.

Run standalone for previews:
    Blender -b --factory-startup --python src/trees.py -- --preview <outdir>
"""
from __future__ import annotations

import math
import sys
import time
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

try:
    import bpy  # noqa: F401
except ImportError:  # pragma: no cover
    bpy = None

ATLAS = 'tree_foliage_atlas.png'
BARK = 'tree_bark.png'
BARK_N = 'tree_bark_normal.png'
ATLAS_SIZE = 2048
BARK_TILE_M = (0.55, 0.85)     # metres covered by one bark texture repeat (U around, V along)

SPECIES: dict[str, dict] = {
    'coast_live_oak':  {'kind': 'tree',  'height_range': (7.0, 12.0), 'crown_radius': 5.5, 'variants': 3, 'habitat': 'hillside'},
    'street_tree':     {'kind': 'tree',  'height_range': (7.0, 11.0), 'crown_radius': 3.3, 'variants': 2, 'habitat': 'street'},
    'monterey_pine':   {'kind': 'tree',  'height_range': (12.0, 20.0), 'crown_radius': 3.8, 'variants': 2, 'habitat': 'yard'},
    'italian_cypress': {'kind': 'tree',  'height_range': (8.0, 13.0), 'crown_radius': 0.7, 'variants': 2, 'habitat': 'yard'},
    'chaparral_shrub': {'kind': 'shrub', 'height_range': (0.8, 2.2), 'crown_radius': 0.8, 'variants': 3, 'habitat': 'hillside'},
    'yard_shrub':      {'kind': 'shrub', 'height_range': (1.0, 2.5), 'crown_radius': 1.0, 'variants': 2, 'habitat': 'yard'},
    'scrub_sapling':   {'kind': 'shrub', 'height_range': (0.6, 1.8), 'crown_radius': 0.35, 'variants': 2, 'habitat': 'foreground'},
}

LODS = ('near', 'mid', 'far', 'xfar')   # xfar: far construction on a ~1/3 budget (hillside, > 1.25 km)

# ============================================================================ atlas layout
# Rows 0-2: twelve 512 px leaf-cluster tiles.  Row 3: one 512 sapling tile and
# twelve 256 px dense "canopy mass" tiles for mid/far cards.
_CLUSTER_TILES = ['oak_a', 'oak_b', 'oak_c', 'broad_a',
                  'broad_b', 'pine_a', 'pine_b', 'cypress_a',
                  'cypress_b', 'shrub_a', 'shrub_b', 'yard_a']
_MASS_TILES = ['m_oak_a', 'm_oak_b', 'm_broad', 'm_pine', 'm_cypress', 'm_shrub',
               'm_oak_c', 'm_pine_b', 'm_yard', 'm_chamise', 'm_sapling', 'm_broad_b']


def _tile_rects() -> dict[str, tuple[int, int, int]]:
    """name -> (x0, y0, size) in atlas pixels (y down, row 0 = top)."""
    r = {}
    for i, n in enumerate(_CLUSTER_TILES):
        r[n] = ((i % 4) * 512, (i // 4) * 512, 512)
    r['sapling_a'] = (0, 1536, 512)
    for i, n in enumerate(_MASS_TILES):
        r[n] = (512 + (i % 6) * 256, 1536 + (i // 6) * 256, 256)
    return r


TILES = _tile_rects()


def tile_uv(name: str, inset_px: float = 1.5):
    """(u0, v0, u1, v1) in Blender UV space (v up) for an atlas tile."""
    x0, y0, s = TILES[name]
    u0 = (x0 + inset_px) / ATLAS_SIZE; u1 = (x0 + s - inset_px) / ATLAS_SIZE
    v1 = 1.0 - (y0 + inset_px) / ATLAS_SIZE; v0 = 1.0 - (y0 + s - inset_px) / ATLAS_SIZE
    return u0, v0, u1, v1


def _seed(*parts) -> int:
    return zlib.crc32('|'.join(str(p) for p in parts).encode()) & 0x7FFFFFFF


# ============================================================================ painting kit
class _Canvas:
    """Supersampled RGBA painting surface (y down). Colours are display sRGB."""

    def __init__(self, size: int):
        self.n = size
        self.rgb = np.zeros((size, size, 3), np.float32)
        self.a = np.zeros((size, size), np.float32)

    def _box(self, xs, ys, pad):
        x0 = max(int(math.floor(min(xs) - pad)), 0); x1 = min(int(math.ceil(max(xs) + pad)) + 1, self.n)
        y0 = max(int(math.floor(min(ys) - pad)), 0); y1 = min(int(math.ceil(max(ys) + pad)) + 1, self.n)
        if x1 <= x0 or y1 <= y0:
            return None
        Y, X = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        return x0, y0, x1, y1, X + 0.5, Y + 0.5

    def line(self, p0, p1, w0, w1, col, shade_across=0.0):
        b = self._box((p0[0], p1[0]), (p0[1], p1[1]), max(w0, w1) + 1)
        if b is None:
            return
        x0, y0, x1, y1, X, Y = b
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        ll = dx * dx + dy * dy + 1e-9
        t = np.clip(((X - p0[0]) * dx + (Y - p0[1]) * dy) / ll, 0, 1)
        px = p0[0] + t * dx - X; py = p0[1] + t * dy - Y
        d = np.sqrt(px * px + py * py)
        w = (w0 + (w1 - w0) * t) * 0.5
        m = d <= w
        if not m.any():
            return
        c = np.asarray(col, np.float32)
        if shade_across:
            side = (px * (-dy) + py * dx) / math.sqrt(ll)
            f = 1.0 - shade_across * np.clip(side / np.maximum(w, 1e-3), -1, 1)
            cc = c[None, None, :] * f[..., None]
        else:
            cc = np.broadcast_to(c, X.shape + (3,))
        sl = (slice(y0, y1), slice(x0, x1))
        self.rgb[sl][m] = cc[m]
        self.a[sl][m] = 1.0

    def leaf(self, base, ang, L, W, col, a=0.7, b=0.9, teeth=0, rib=0.10, curl=0.0,
             shadow=0.15, gloss=0.08):
        """Leaf blade from ``base`` toward angle ``ang`` (0 = up, clockwise)."""
        dx, dy = math.sin(ang), -math.cos(ang)
        tip = (base[0] + dx * L, base[1] + dy * L)
        b_ = self._box((base[0], tip[0]), (base[1], tip[1]), W * 0.6 + 2)
        if b_ is None:
            return
        x0, y0, x1, y1, X, Y = b_
        rx = X - base[0]; ry = Y - base[1]
        u = (rx * dx + ry * dy) / L
        v = (rx * -dy + ry * dx) / (W * 0.5)
        v = v - curl * (u - 0.5) ** 2 * 4  # slight bend of the blade
        uc = np.clip(u, 1e-4, 1 - 1e-4)
        peak = (a / (a + b)) ** a * (b / (a + b)) ** b
        prof = uc ** a * (1 - uc) ** b / peak
        if teeth:
            prof = prof * (1 - 0.13 * np.abs(np.sin(uc * teeth * math.pi)))
        inside = (u > 0) & (u < 1) & (np.abs(v) < prof)
        sl = (slice(y0, y1), slice(x0, x1))
        if shadow > 0:
            # contact shadow on what is already painted below this leaf
            sh = (u > -0.05) & (u < 1.08) & (np.abs(v) < prof * 1.5 + 0.35) & ~inside
            self.rgb[sl][sh] *= (1 - shadow)
        if not inside.any():
            return
        c = np.asarray(col, np.float32)
        vn = v / np.maximum(prof, 1e-3)
        f = (0.92 + 0.12 * uc) * (1.0 - 0.12 * vn)              # base darker, one half lit
        f = f + gloss * np.exp(-((vn + 0.35) ** 2) / 0.05) * (1 - uc)  # soft sheen stripe
        f = np.where(np.abs(v) < rib * (1 - uc) + 0.02, f * 1.10 + 0.02, f)  # midrib
        cc = c[None, None, :] * f[..., None]
        self.rgb[sl][inside] = cc[inside]
        self.a[sl][inside] = 1.0

    def blob(self, cx, cy, r, col, soft_dark=0.0):
        b = self._box((cx,), (cy,), r + 1)
        if b is None:
            return
        x0, y0, x1, y1, X, Y = b
        d = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2) / r
        m = d <= 1
        c = np.asarray(col, np.float32)
        f = 1 - soft_dark * d
        sl = (slice(y0, y1), slice(x0, x1))
        self.rgb[sl][m] = (c[None, None, :] * f[..., None])[m]
        self.a[sl][m] = 1.0

    def finish(self, out_size: int, margin: int = 6) -> np.ndarray:
        """Downsample with coverage-weighted colour, binary alpha, dilated RGB."""
        k = self.n // out_size
        a = self.a.reshape(out_size, k, out_size, k).mean((1, 3))
        prem = (self.rgb * self.a[..., None]).reshape(out_size, k, out_size, k, 3).mean((1, 3))
        rgb = prem / np.maximum(a[..., None], 1e-4)
        alpha = (a >= 0.5).astype(np.float32)
        alpha[:margin, :] = 0; alpha[-margin:, :] = 0; alpha[:, :margin] = 0; alpha[:, -margin:] = 0
        # dilate colour into transparent texels (no dark halos under filtering / mips)
        fill = rgb * alpha[..., None]
        acc_c = np.zeros_like(fill); acc_a = np.zeros_like(alpha)
        for s in (2.0, 6.0, 20.0):
            bc = C.gaussian_blur_wrap(fill, s); ba = C.gaussian_blur_wrap(alpha, s)
            ok = (acc_a < 1e-3) & (ba > 1e-3)
            acc_c[ok] = bc[ok] / ba[ok][:, None]; acc_a[ok] = 1
        mean = fill.reshape(-1, 3).sum(0) / max(alpha.sum(), 1)
        acc_c[acc_a < 1e-3] = mean
        rgb = np.where(alpha[..., None] > 0, rgb, acc_c)
        return np.concatenate([np.clip(rgb, 0, 1), alpha[..., None]], -1)


def _jit(rng, col, hue=0.04, val=0.12):
    """Random value / hue variation of an sRGB colour."""
    c = np.asarray(col, np.float64) * (1 + rng.normal(0, val))
    shift = rng.normal(0, hue)
    c = c + np.array([shift, shift * 0.4, -shift * 0.6]) * c.mean()
    return np.clip(c, 0, 1)


def _rot(v, a):
    return a + v


# ---------------------------------------------------------------- 2-D twig skeletons
def _twig_system(rng, n, base, ang0, length, depth, spread=(0.6, 1.0), side_len=0.55,
                 n_side=(4, 7), curve=0.25, w0=10.0):
    """Recursive 2-D twig. Returns segments [(p0, p1, w0, w1, depth)] and leaf
    sites [(pos, ang, along, depth)] in canvas pixels."""
    segs, sites = [], []

    def grow(p, ang, L, d, w):
        nseg = max(3, int(L / (n * 0.035)))
        pts = [p]; angs = [ang]
        bend = rng.normal(0, curve)
        for i in range(nseg):
            ang = ang + bend / nseg + rng.normal(0, 0.06)
            q = (pts[-1][0] + math.sin(ang) * L / nseg, pts[-1][1] - math.cos(ang) * L / nseg)
            pts.append(q); angs.append(ang)
        for i in range(nseg):
            t0, t1 = i / nseg, (i + 1) / nseg
            segs.append((pts[i], pts[i + 1], w * (1 - 0.7 * t0), w * (1 - 0.7 * t1), d))
            sites.append((pts[i + 1], angs[i + 1], t1, d))
        if d < depth:
            k = rng.integers(*n_side) if d == 0 else rng.integers(max(2, n_side[0] - 2), n_side[1] - 1)
            side = 1 if rng.random() < 0.5 else -1
            for j in range(k):
                t = 0.15 + 0.8 * (j + rng.uniform(0.1, 0.9)) / k
                idx = min(int(t * nseg), nseg - 1)
                q = pts[idx]
                side = -side
                a2 = angs[idx] + side * rng.uniform(*spread)
                grow(q, a2, L * side_len * rng.uniform(0.7, 1.1) * (1.15 - 0.5 * t), d + 1, w * 0.55)

    grow(base, ang0, length, 0, w0)
    return segs, sites


# ---------------------------------------------------------------- cluster tiles
# Nominal leaf colours (display sRGB). Painted tiles average ~0.8x these after
# leaf shading and contact shadows, so the atlas mean lands at linear green
# ~0.085-0.09 (top of the real-foliage band) with an olive hue: under the
# magenta dusk light olive reads like the photo's trees, bluer greens read grey.
_LEAF_GAIN = np.array([1.60, 1.50, 1.80])   # v3: lighter, warmer: the photo's trees are yellow-olive
_LEAF_COL = {k: tuple(np.array(v) * _LEAF_GAIN) for k, v in {
    'oak':     (0.300, 0.330, 0.165),
    'broad':   (0.320, 0.355, 0.175),
    'pine':    (0.255, 0.290, 0.170),
    'cypress': (0.205, 0.245, 0.160),
    'shrub':   (0.320, 0.330, 0.210),
    'chamise': (0.315, 0.310, 0.210),
    'yard':    (0.275, 0.315, 0.175),
    'sapling': (0.340, 0.345, 0.235),
}.items()}
# Card shading (A/B-tested v3 against the photo's soft, fine-grained canopies)
FOLIAGE_NORMAL_W = (0.66, 0.28, 0.06)   # crown, lobe, card (v2: 0.52, 0.33, 0.15)
LOBE_AO = 0.14                          # darker lobe undersides (clump structure, esp. on the web)
CARD_VAR = 0.08                         # per-card brightness jitter (the web crowns rely on it)
CARD_SHELL_RAND = 0.5                   # oak/street: normal randomness of outer-shell cards (1 = as interior)
CARD_CAP = 0.55                         # oak/street: crown-normal z above which cap cards face out/down (None = off)
CARD_SPIN = 0.6                         # oak/street: in-plane twist (rad, std) of outer-shell cards
CARD_SHELL = dict(n_rand_shell=CARD_SHELL_RAND, cap=CARD_CAP, cap_down=0.2, spin=CARD_SPIN)
FOLIAGE_SPECULAR = 0.15                 # Principled 'Specular IOR Level' (0.5 = default)
# Backlight glow in the per-card tint (trees only; exports as vertex colour):
# lum = 1 + (GLOW_BASE - 1) * strength + GLOW_GAIN * glow; channel c *= 1 + GLOW_WARM[c] * glow - GLOW_COOL[c] * (1 - glow) + GLOW_CAP[c] * cap
# (cards are then scaled to fit <= 1 per card, keeping their hue). Combined with the
# per-tree families below, the glow mostly redistributes: the mean card tint rises only
# ~2-3% (FAMILY_LEVEL sets the level) and the hue terms run at 0.5-0.7 of the stand-alone
# variant, because golden-family trees are already warm. A stronger glow (0.84, 0.34) gave
# brighter tops but more large-scale contrast (>8 px band, blur std) than the photo's.
GLOW_HF = (0.30, 0.95)                  # crown height fraction where the glow ramps in
GLOW_RIM = 0.20                         # glow of the outer side shell
GLOW_BASE, GLOW_GAIN = 0.98, 0.22
GLOW_WARM = (0.014, 0.0, -0.20)         # glowing cards: warmer, yellow-olive (less blue)
GLOW_COOL = (0.025, 0.0, -0.06)         # shaded lower / inner cards: less red, a bit more blue -> darker, greyer green
GLOW_CAP = (0.014, 0.0, -0.05)          # warm caps on the upper side of each leaf clump
TINT_FLOOR = 0.6                        # glow trees: minimum card tint luminance (hue kept)
_DRY_COL = [(0.42, 0.33, 0.19), (0.36, 0.26, 0.15), (0.47, 0.40, 0.24)]
_TWIG_COL = (0.27, 0.23, 0.19)

# Per-tree colour families. The photo mixes yellow-olive, dark green and grey/blue-green
# trees; independent per-channel jitter made every tree the same mid-green. The tree tiles
# of the atlas (oak/broad/pine/cypress, not the shrubs') are painted TREE_ATLAS_GAIN
# brighter (linear) and each tree's instance tint (always <= 1: the web's COLOR_0 is
# quantized to a clamped 8 bits) picks a family. Family colours are linear multipliers
# relative to the pre-gain atlas (1 = the old nominal colour); bark keeps the old jitter.
TREE_ATLAS_GAIN = 1.34
_TREE_TILE_PREFIX = ('oak_', 'broad_', 'pine_', 'cypress_', 'm_oak', 'm_broad', 'm_pine', 'm_cypress')
LEAF_FAMILIES = (
    ('deep',   (0.80, 0.92, 0.68)),   # dark glossy evergreens (magnolia, ficus, shaded oak)
    ('grey',   (0.86, 0.92, 1.08)),   # grey-green (eucalyptus, olive, pine): R,G,B closer together, not teal
    ('olive',  (1.06, 1.06, 0.90)),   # mid olive
    ('golden', (1.30, 1.24, 0.98)),   # yellow-olive, lit by the afterglow (plane, sycamore, oak); R > G, not lime
)
FAMILY_WEIGHTS = {   # probabilities of deep, grey, olive, golden per tree species
    'street_tree':     (0.25, 0.07, 0.23, 0.45),
    'coast_live_oak':  (0.35, 0.08, 0.37, 0.20),
    'monterey_pine':   (0.50, 0.35, 0.15, 0.00),
    'italian_cypress': (0.75, 0.15, 0.10, 0.00),
}
# Level of the families per species (hue ratios kept). Oak and street trees use the
# shell / cap card orientation (CARD_SHELL), which shows fewer back faces and renders
# their crowns ~20-25% brighter in Cycles, so their families sit lower (fitted so the
# photo-match tree lands at the photo's level); conifers keep the family level.
# Measured in Cycles only: refit this first if three.js crowns come out darker.
FAMILY_LEVEL = {'street_tree': 0.72, 'coast_live_oak': 0.72, 'monterey_pine': 0.93, 'italian_cypress': 0.93}


def leaf_tint(species, u_fam, u_val, u_hue):
    """Instance foliage tint for a tree from three uniforms in [0, 1] (None for shrubs)."""
    w = FAMILY_WEIGHTS.get(species)
    if w is None:
        return None
    cdf = np.cumsum(w) / np.sum(w)
    k = int(np.searchsorted(cdf, min(max(u_fam, 0.0), 0.999999), side='right'))
    k = min(k, max(i for i, p in enumerate(w) if p > 0))
    col = np.array(LEAF_FAMILIES[k][1], np.float64)
    v = 0.92 + 0.08 * min(max(u_val, 0.0), 1.0)          # modest value spread within a family
    h = (min(max(u_hue, 0.0), 1.0) - 0.5) * 0.06          # +-3% warm/cool
    col = col * FAMILY_LEVEL.get(species, 1.0) * v * np.array([1 + h, 1.0, 1 - h])
    return tuple(float(c) for c in np.clip(col / TREE_ATLAS_GAIN, 0.0, 1.0))


def _inside_disc(p, n, r=0.47):
    return (p[0] / n - 0.5) ** 2 + (p[1] / n - 0.5) ** 2 < r * r


def _paint_broadleaf_cluster(rng, n, fam, leaf_len, leaf_w, density, dry=0.05, teeth=0,
                             a=0.7, b=0.9, under=0.15, twig_depth=2, side_len=0.55,
                             compound=False):
    cv = _Canvas(n)
    segs, sites = _twig_system(rng, n, (n * 0.5 + rng.normal(0, n * 0.02), n * 0.985),
                               rng.normal(0, 0.12), n * 0.80, twig_depth, side_len=side_len,
                               w0=n * 0.011)
    for p0, p1, w0, w1, d in segs:
        cv.line(p0, p1, w0, w1, _jit(rng, _TWIG_COL, 0.01, 0.08), shade_across=0.3)
    base = np.array(_LEAF_COL[fam])
    order = rng.permutation(len(sites))
    for si in order:
        pos, ang, along, d = sites[si]
        if along < 0.15 and d == 0:
            continue
        k = rng.poisson(density * (0.5 + along))
        for _ in range(k):
            side = rng.choice((-1, 1))
            la = ang + side * rng.uniform(0.35, 1.25) + rng.normal(0, 0.15)
            L = leaf_len * rng.uniform(0.7, 1.15) * (0.75 + 0.25 * along)
            off = (pos[0] + rng.normal(0, leaf_w * 0.3), pos[1] + rng.normal(0, leaf_w * 0.3))
            tip = (off[0] + math.sin(la) * L, off[1] - math.cos(la) * L)
            if not (_inside_disc(tip, n) and _inside_disc(off, n)):
                continue
            r = rng.random()
            if r < dry:
                col = _jit(rng, _DRY_COL[rng.integers(3)], 0.02, 0.1)
            elif r < dry + under:
                col = _jit(rng, base * np.array([1.30, 1.18, 1.35]), 0.03, 0.08)  # pale underside
            else:
                col = _jit(rng, base, 0.05, 0.13)
            if compound:
                _compound_leaf(cv, rng, off, la, L * 2.2, leaf_w, col)
            else:
                cv.line(off, (off[0] + math.sin(la) * L * 0.12, off[1] - math.cos(la) * L * 0.12),
                        n * 0.003, n * 0.0025, col * 0.8)
                cv.leaf(off, la, L, leaf_w * rng.uniform(0.8, 1.15), col, a=a, b=b, teeth=teeth,
                        curl=rng.normal(0, 0.15))
    return cv


def _compound_leaf(cv, rng, base, ang, L, w, col):
    """Pinnate leaf (ash / pistache): rachis with paired lanceolate leaflets."""
    tip = (base[0] + math.sin(ang) * L, base[1] - math.cos(ang) * L)
    cv.line(base, tip, w * 0.12, w * 0.06, col * 0.75)
    npair = rng.integers(3, 6)
    for j in range(npair):
        t = 0.25 + 0.7 * j / max(npair - 1, 1)
        p = (base[0] + math.sin(ang) * L * t, base[1] - math.cos(ang) * L * t)
        for s in (-1, 1):
            la = ang + s * rng.uniform(0.7, 1.0)
            cv.leaf(p, la, L * 0.36 * rng.uniform(0.85, 1.1), w * 0.8, _jit(rng, col, 0.02, 0.06),
                    a=0.55, b=1.25, shadow=0.15)
    cv.leaf(tip, ang + rng.normal(0, 0.2), L * 0.34, w * 0.8, col, a=0.55, b=1.25, shadow=0.15)


def _paint_pine(rng, n, long=True):
    """Monterey-pine spray: a short woody twig whose branchlets end in dense,
    upturned bottle-brush tufts of long needles (bundles of three). The tufts,
    not the twig, make the silhouette: at 20-150 m a pine crown reads as fuzzy
    dark clumps, so each tuft gets a dark needle-mass core under its needles."""
    cv = _Canvas(n)
    base = np.array(_LEAF_COL['pine'])
    segs, sites = _twig_system(rng, n, (n * 0.5, n * 0.985), rng.normal(0, 0.1), n * 0.56, 1,
                               spread=(0.35, 0.8), side_len=0.55, n_side=(5, 8), w0=n * 0.015)
    for p0, p1, w0, w1, d in segs:
        cv.line(p0, p1, w0, w1, _jit(rng, (0.30, 0.23, 0.18), 0.01, 0.08), shade_across=0.3)
    nl = n * (0.12 if long else 0.095)
    tips = [s_ for s_ in sites if s_[2] > 0.35]
    tips.sort(key=lambda s_: -s_[0][1])      # lower tufts first, upper ones overlap them
    for pos, ang, along, d in tips:
        # dark core of the tuft (needle bases and shaded inner needles)
        cx = pos[0] + math.sin(ang) * nl * 0.35; cy = pos[1] - math.cos(ang) * nl * 0.35
        cv.blob(cx, cy, nl * rng.uniform(0.22, 0.32), base * rng.uniform(0.50, 0.62), 0.25)
        k = int(rng.poisson(95 * (0.35 + along)))
        for _ in range(k):
            la = ang + rng.normal(0, 0.62) * (1.15 - 0.5 * along)
            L = nl * rng.uniform(0.55, 1.1)
            p0 = (pos[0] + rng.normal(0, nl * 0.05), pos[1] + rng.normal(0, nl * 0.05))
            p1 = (p0[0] + math.sin(la) * L, p0[1] - math.cos(la) * L)
            if not _inside_disc(p1, n):
                continue
            col = _jit(rng, base, 0.03, 0.16) if rng.random() > 0.03 else _jit(rng, _DRY_COL[1], 0.02, 0.1)
            cv.line(p0, p1, n * 0.0040, n * 0.0016, col, shade_across=0.25)
    return cv


def _paint_cypress(rng, n):
    cv = _Canvas(n)
    base = np.array(_LEAF_COL['cypress'])

    def frond(p, ang, L, d, w):
        nseg = max(4, int(L / (n * 0.02)))
        pts = [p]
        for i in range(nseg):
            ang += rng.normal(0, 0.05)
            pts.append((pts[-1][0] + math.sin(ang) * L / nseg, pts[-1][1] - math.cos(ang) * L / nseg))
        col = _jit(rng, base, 0.03, 0.12)
        for i in range(nseg):
            t = i / nseg
            cv.line(pts[i], pts[i + 1], w * (1 - 0.5 * t), w * (1 - 0.5 * (t + 1 / nseg)), col, shade_across=0.35)
            # scale-leaf bumps
            q = pts[i + 1]
            cv.blob(q[0] + rng.normal(0, w * 0.2), q[1] + rng.normal(0, w * 0.2), w * 0.55, col * rng.uniform(0.9, 1.15), 0.3)
        if d < 2:
            k = int(nseg * 0.9)
            for j in range(k):
                t = 0.1 + 0.85 * j / k
                q = pts[int(t * nseg)]
                s = 1 if j % 2 else -1
                frond(q, ang + s * rng.uniform(0.5, 0.9), L * 0.42 * (1.1 - 0.6 * t), d + 1, w * 0.72)

    for k in range(5):
        frond((n * 0.5 + rng.normal(0, n * 0.03), n * 0.97), rng.normal(0, 0.35), n * rng.uniform(0.55, 0.8), 0, n * 0.014)
    return cv


def _paint_chamise(rng, n):
    """Chamise / sage-like twig cluster: needle-leaf fascicles on wiry stems."""
    cv = _Canvas(n)
    base = np.array(_LEAF_COL['chamise'])
    segs, sites = _twig_system(rng, n, (n * 0.5, n * 0.985), rng.normal(0, 0.1), n * 0.8, 2,
                               spread=(0.3, 0.7), side_len=0.6, n_side=(4, 7), w0=n * 0.008)
    for p0, p1, w0, w1, d in segs:
        cv.line(p0, p1, w0, w1, _jit(rng, (0.30, 0.25, 0.21), 0.01, 0.1), shade_across=0.3)
    for si in rng.permutation(len(sites)):
        pos, ang, along, d = sites[si]
        for _ in range(int(rng.poisson(13 * (0.3 + along)))):
            la = ang + rng.normal(0, 0.9)
            L = n * rng.uniform(0.02, 0.045)
            p1 = (pos[0] + math.sin(la) * L, pos[1] - math.cos(la) * L)
            if _inside_disc(p1, n):
                col = _jit(rng, base, 0.04, 0.14) if rng.random() > 0.1 else _jit(rng, _DRY_COL[0], 0.02, 0.1)
                cv.line(pos, p1, n * 0.006, n * 0.003, col)
    return cv


def _paint_mass(rng, n, fam, leaf_px, kind='broad', lobes=7, fill=0.78, core_dark=0.92, top_light=0.12,
                dry=0.03, tall=1.0):
    """Dense canopy-mass tile for mid/far cards: a lumpy 'cauliflower' of leaf
    florets (irregular outline, each floret lighter on top), a dark core so the
    card stays opaque under mip filtering, and leaves breaking the outline."""
    cv = _Canvas(n)
    base = np.array(_LEAF_COL[fam])
    nf = lobes * 2 + 2
    fl = []
    for i in range(nf):
        a = rng.uniform(0, 2 * math.pi); d = math.sqrt(rng.random()) * 0.27
        if kind == 'cypress':
            fx = 0.5 + rng.normal(0, 0.09); fy = 0.12 + 0.76 * (i + rng.random()) / nf
            r = rng.uniform(0.10, 0.16) * (1.0 - 0.35 * abs(fy - 0.55) / 0.45)
        else:
            fx = 0.5 + d * math.cos(a); fy = 0.53 + d * math.sin(a) * tall * 0.85
            r = rng.uniform(0.09, 0.17) * (1.15 - d)
        fl.append((fx * n, fy * n, r * n, rng.uniform(0, 6.28), rng.uniform(0.85, 1.12)))
    if kind != 'cypress':   # a central floret so the mass never has a hole in the middle
        fl.append((n * 0.5, n * 0.55, n * 0.16, rng.uniform(0, 6.28), 0.9))
    fl.sort(key=lambda f: -f[1])        # paint bottom florets first, upper ones overlap them
    Y, X = np.mgrid[0:n, 0:n].astype(np.float32) + 0.5
    for fx, fy, r, ph, val in fl:
        dx = X - fx; dy = Y - fy
        ang = np.arctan2(dy, dx)
        rr = r * (1 + 0.13 * np.sin(3 * ang + ph) + 0.08 * np.sin(5 * ang + 2 * ph) + 0.05 * np.sin(9 * ang + ph))
        d = np.sqrt(dx * dx + dy * dy)
        m = d < rr * 0.82
        if not m.any():
            continue
        # floret shading: lighter toward its top, darker underneath
        sh = core_dark * val * (1.06 + 0.10 * np.clip(-dy / r, -1, 1) + 0.05 * (1 - d / r))
        cv.rgb[m] = (base[None, :] * sh[m][:, None]).astype(np.float32)
        cv.a[m] = 1
    # leaves over every floret (denser on floret tops), breaking the outline
    cnt = int(fill * n * n / (leaf_px * leaf_px * 0.45))
    fl_arr = np.array([(f[0], f[1], f[2]) for f in fl])
    w = fl_arr[:, 2] ** 2; w = w / w.sum()
    pick = rng.choice(len(fl_arr), cnt, p=w)
    pts = []
    for j in pick:
        fx, fy, r = fl_arr[j]
        a = rng.uniform(0, 2 * math.pi); rr = r * (rng.random() ** 0.6) * 1.02
        y = fy + rr * math.sin(a) * (0.8 if math.sin(a) > 0 else 1.0)
        pts.append((fx + rr * math.cos(a), y, (fy - y) / r, rr / r))
    pts.sort(key=lambda p: -p[1])     # bottom first, so top leaves stay visible
    for x, y, up, rel in pts:
        if not _inside_disc((x, y), n, 0.475):
            continue
        shade = 1.03 + 0.07 * np.clip(up, -1, 1) + top_light * (1 - 2 * y / n)
        shade *= 0.94 + 0.08 * rel
        if rng.random() < dry:
            col = _jit(rng, _DRY_COL[rng.integers(3)], 0.02, 0.1)
        else:
            col = _jit(rng, base * shade, 0.04, 0.12)
        ang = rng.uniform(-math.pi, math.pi) if kind != 'cypress' else rng.normal(0, 0.4)
        if kind == 'pine':
            L = leaf_px * rng.uniform(1.6, 2.6)
            cv.line((x, y), (x + math.sin(ang) * L, y - math.cos(ang) * L), leaf_px * 0.22, leaf_px * 0.1, col)
        elif kind == 'cypress':
            cv.blob(x, y, leaf_px * rng.uniform(0.35, 0.6), col, 0.35)
        else:
            cv.leaf((x, y), ang, leaf_px * rng.uniform(0.8, 1.2), leaf_px * 0.55, col, shadow=0.12, gloss=0.04)
    return cv


def paint_atlas() -> np.ndarray:
    """Paint the 2048x2048 foliage atlas (RGBA, row 0 = top)."""
    t0 = time.time()
    atlas = np.zeros((ATLAS_SIZE, ATLAS_SIZE, 4), np.float32)
    S = 1024  # supersampled canvas for a 512 tile
    jobs = {
        'oak_a': lambda r: _paint_broadleaf_cluster(r, S, 'oak', S * 0.050, S * 0.030, 5.0, dry=0.04, teeth=5, a=0.75, b=0.85),
        'oak_b': lambda r: _paint_broadleaf_cluster(r, S, 'oak', S * 0.045, S * 0.028, 6.0, dry=0.03, teeth=5, a=0.8, b=0.8, twig_depth=2),
        'oak_c': lambda r: _paint_broadleaf_cluster(r, S, 'oak', S * 0.048, S * 0.030, 4.2, dry=0.12, teeth=5, a=0.75, b=0.85),
        'broad_a': lambda r: _paint_broadleaf_cluster(r, S, 'broad', S * 0.050, S * 0.026, 1.7, dry=0.03, compound=True, under=0.1),
        'broad_b': lambda r: _paint_broadleaf_cluster(r, S, 'broad', S * 0.075, S * 0.040, 3.2, dry=0.04, a=0.6, b=1.15, under=0.12),
        'pine_a': lambda r: _paint_pine(r, S, True),
        'pine_b': lambda r: _paint_pine(r, S, False),
        'cypress_a': lambda r: _paint_cypress(r, S),
        'cypress_b': lambda r: _paint_cypress(r, S),
        'shrub_a': lambda r: _paint_broadleaf_cluster(r, S, 'shrub', S * 0.032, S * 0.018, 6.0, dry=0.06, teeth=3, a=1.2, b=0.6, twig_depth=3, side_len=0.6),
        'shrub_b': lambda r: _paint_chamise(r, S),
        'yard_a': lambda r: _paint_broadleaf_cluster(r, S, 'yard', S * 0.040, S * 0.026, 8.0, dry=0.01, a=1.0, b=0.7, twig_depth=3, side_len=0.6, under=0.08),
        'sapling_a': lambda r: _paint_broadleaf_cluster(r, S, 'sapling', S * 0.060, S * 0.022, 1.8, dry=0.10, a=0.6, b=1.1, twig_depth=2, side_len=0.6, under=0.25),
    }
    M = 512  # supersampled canvas for a 256 mass tile
    mass = {
        'm_oak_a': lambda r: _paint_mass(r, M, 'oak', M * 0.035),
        'm_oak_b': lambda r: _paint_mass(r, M, 'oak', M * 0.030, lobes=9),
        'm_oak_c': lambda r: _paint_mass(r, M, 'oak', M * 0.033, lobes=6, dry=0.10),
        'm_broad': lambda r: _paint_mass(r, M, 'broad', M * 0.040),
        'm_broad_b': lambda r: _paint_mass(r, M, 'broad', M * 0.036, lobes=9),
        'm_pine': lambda r: _paint_mass(r, M, 'pine', M * 0.03, kind='pine', lobes=6, core_dark=0.5),
        'm_pine_b': lambda r: _paint_mass(r, M, 'pine', M * 0.028, kind='pine', lobes=8, core_dark=0.5),
        'm_cypress': lambda r: _paint_mass(r, M, 'cypress', M * 0.035, kind='cypress', lobes=7, core_dark=0.6),
        'm_shrub': lambda r: _paint_mass(r, M, 'shrub', M * 0.028, lobes=8, dry=0.06),
        'm_chamise': lambda r: _paint_mass(r, M, 'chamise', M * 0.02, kind='pine', lobes=8, dry=0.08),
        'm_yard': lambda r: _paint_mass(r, M, 'yard', M * 0.03, lobes=9, fill=0.9),
        'm_sapling': lambda r: _paint_mass(r, M, 'sapling', M * 0.04, lobes=5, fill=0.6, dry=0.1),
    }
    for name, fn in list(jobs.items()) + list(mass.items()):
        rng = np.random.default_rng(_seed('atlas', name))
        cv = fn(rng)
        x0, y0, s = TILES[name]
        tile = cv.finish(s, margin=6 if s == 512 else 4)
        if name.startswith(_TREE_TILE_PREFIX):   # headroom for the per-tree colour families
            tile[..., :3] = np.clip(C.linear_to_srgb(C.srgb_to_linear(tile[..., :3]) * TREE_ATLAS_GAIN), 0, 1)
        atlas[y0:y0 + s, x0:x0 + s] = tile
    print(f'[trees] atlas painted in {time.time() - t0:.1f}s')
    return atlas


# ---------------------------------------------------------------- bark
def _fbm_aniso(shape, fx, fy, octaves, persistence=0.5, seed=0):
    rng = np.random.default_rng(seed)
    h, w = shape
    out = np.zeros(shape); amp = 1.0; tot = 0.0
    for o in range(octaves):
        gx = max(1, int(fx * 2 ** o)); gy = max(1, int(fy * 2 ** o))
        out += amp * C._bicubic_wrap(rng.random((gy, gx)), h, w)
        tot += amp; amp *= persistence
    return out / tot


def _worley_f1f2(size, nx, ny, seed, warp=None, aniso=0.38):
    """Tileable anisotropic Worley noise (F1, F2 in pixels); cells are
    size/nx wide and size/ny tall, so nx > ny gives vertically long plates."""
    rng = np.random.default_rng(seed)
    pts = rng.random((ny, nx, 2))
    ys, xs = np.mgrid[0:size, 0:size].astype(np.float64)
    gx = (xs + 0.5) / size * nx; gy = (ys + 0.5) / size * ny
    if warp is not None:
        gx = gx + warp[0]; gy = gy + warp[1]
    cx = np.floor(gx).astype(int); cy = np.floor(gy).astype(int)
    f1 = np.full((size, size), 1e9); f2 = np.full((size, size), 1e9)
    sx, sy = size / nx, size / ny          # measure distances in pixels so fissures have even width
    for dy in (-1, 0, 1):
        for dx in (-2, -1, 0, 1, 2):
            ix = (cx + dx) % nx; iy = (cy + dy) % ny
            p = pts[iy, ix]
            ddx = (cx + dx + p[..., 0] - gx) * sx; ddy = (cy + dy + p[..., 1] - gy) * sy * aniso
            d = np.sqrt(ddx * ddx + ddy * ddy)
            f2 = np.where(d < f1, f1, np.minimum(f2, d)); f1 = np.minimum(f1, d)
    return f1, f2


def paint_bark(size=1024):
    """Grey-brown furrowed bark (tiling): vertically elongated plates split by
    dark meandering fissures, fine fibrous grain and pale lichen. Returns
    (albedo sRGB, tangent-space normal)."""
    sh = (size, size)
    wx = (_fbm_aniso(sh, 3, 2, 4, seed=21) - 0.5) * 0.9
    wy = (_fbm_aniso(sh, 2, 3, 3, seed=22) - 0.5) * 0.5
    f1, f2 = _worley_f1f2(size, 11, 2, 23, (wx, wy * 0.3), aniso=0.2)
    edge = f2 - f1                                    # 0 on plate borders
    fissure = 1 - _smooth01(edge / 11.0)
    g1, g2 = _worley_f1f2(size, 32, 7, 28, (wx * 2, wy))
    crack = 1 - _smooth01((g2 - g1) / 5.0)            # finer secondary splits in the plates
    plate_id = _fbm_aniso(sh, 11, 4, 2, seed=24)
    grain = _fbm_aniso(sh, 90, 6, 3, 0.6, seed=25)  # fibrous vertical grain
    fine = _fbm_aniso(sh, 48, 48, 3, seed=26)
    h = (1 - 0.85 * fissure) * (0.45 + 0.55 * _smooth01(edge / 30.0)) * (1 - 0.1 * crack) + 0.13 * grain + 0.10 * fine
    h = (h - h.min()) / (h.max() - h.min())
    lichen = np.clip((_fbm_aniso(sh, 6, 6, 5, seed=27) - 0.6) * 5, 0, 1) * (1 - fissure)
    dark = np.array([0.15, 0.13, 0.115]); light = np.array([0.44, 0.40, 0.35])
    col = dark + (light - dark) * (h ** 0.8)[..., None]
    col *= (0.88 + 0.24 * plate_id)[..., None]
    col *= (0.93 + 0.14 * grain)[..., None]
    col = col * (1 - 0.55 * lichen[..., None]) + np.array([0.52, 0.53, 0.46]) * 0.55 * lichen[..., None]
    nrm = C.height_to_normal(C.gaussian_blur_wrap(h, 0.7), strength=size / 110.0)
    return np.clip(col, 0, 1), nrm


_TEX_DONE = False


def ensure_textures(force: bool = False) -> None:
    """Write the atlas + bark textures to TEX_DIR if missing (or ``force``)."""
    global _TEX_DONE
    if _TEX_DONE and not force:
        return
    paths = [C.tex_path(n) for n in (ATLAS, BARK, BARK_N)]
    if force or not all(p.exists() for p in paths):
        C.save_image(ATLAS, paint_atlas())
        alb, nrm = paint_bark()
        C.save_image(BARK, alb)
        C.save_image(BARK_N, nrm)
        if bpy is not None:
            for img in bpy.data.images:
                if img.filepath and Path(bpy.path.abspath(img.filepath)).name in (ATLAS, BARK, BARK_N):
                    img.reload()
    _TEX_DONE = True


# ============================================================================ skeletons
_Z = np.array([0.0, 0.0, 1.0])


def _norm(v):
    v = np.asarray(v, np.float64)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-12)


def _smooth01(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


class _Branch:
    __slots__ = ('pts', 'rad', 'level', 'parent', 'ph0', 'ph1', 'lobe', 'cum', 'length')

    def __init__(self, pts, rad, level, parent, ph0, ph1, lobe):
        self.pts = np.asarray(pts, np.float64); self.rad = np.asarray(rad, np.float64)
        self.level = level; self.parent = parent; self.ph0 = ph0; self.ph1 = ph1; self.lobe = lobe
        seg = np.linalg.norm(np.diff(self.pts, axis=0), axis=1)
        self.cum = np.concatenate([[0], np.cumsum(seg)]); self.length = float(self.cum[-1])

    def sample(self, t):
        """Position, unit tangent and radius at arc-length fraction t."""
        s = np.clip(t, 0, 1) * self.length
        i = int(np.clip(np.searchsorted(self.cum, s) - 1, 0, len(self.pts) - 2))
        f = (s - self.cum[i]) / max(self.cum[i + 1] - self.cum[i], 1e-9)
        p = self.pts[i] + (self.pts[i + 1] - self.pts[i]) * f
        tan = _norm(self.pts[i + 1] - self.pts[i])
        r = self.rad[i] + (self.rad[i + 1] - self.rad[i]) * f
        return p, tan, r

    def phase(self, t):
        return self.ph0 + (self.ph1 - self.ph0) * _smooth01(np.asarray(t) / 0.35)


def _child_dir(tan, down, roll):
    ref = np.cross(tan, _Z)
    if np.linalg.norm(ref) < 1e-4:
        ref = np.array([1.0, 0.0, 0.0])
    u = _norm(ref); v = np.cross(tan, u)
    ax = math.cos(roll) * u + math.sin(roll) * v
    return _norm(tan * math.cos(down) + ax * math.sin(down))


class _Skel:
    def __init__(self):
        self.br: list[_Branch] = []
        self.nlobe = 0

    def new_lobe(self):
        self.nlobe += 1
        return self.nlobe - 1


def _grow(sk, P, rng, start, d, length, r0, level, parent=-1, ph0=0.0, ph1=0.0, lobe=-1, env=None):
    L = P['lv'][level]
    seg = L.get('seg', 0.5)
    nseg = int(np.clip(math.ceil(length / seg), 2, L.get('max_seg', 14)))
    pts = [np.asarray(start, np.float64)]
    dd = _norm(d); h = length / nseg
    gn = L.get('gnarl', 0.05)
    bend = rng.normal(0, L.get('bend', 0.0), 3)
    for i in range(nseg):
        dd = dd + _Z * L.get('trop', 0.0) * h + bend * h + rng.normal(0, gn, 3) * math.sqrt(h)
        if 'zmin_grow' in L:
            dd[2] = max(dd[2], L['zmin_grow'])
        dd = _norm(dd)
        pts.append(pts[-1] + dd * h)
    pts = np.array(pts)
    t = np.linspace(0, 1, nseg + 1)
    rad = r0 * (1 - (1 - L.get('tip', 0.25)) * t ** L.get('tp', 1.0))
    if level == 0 and P.get('flare', 0) > 0:
        z = pts[:, 2] - pts[0, 2]
        rad = rad * (1 + P['flare'] * np.exp(-np.maximum(z, 0) / P.get('flare_h', 0.5)))
    if L.get('lobe_here'):
        lobe = sk.new_lobe()
    sk.br.append(_Branch(pts, rad, level, parent, ph0, ph1, lobe))
    me = len(sk.br) - 1
    b = sk.br[me]
    if level + 1 >= len(P['lv']):
        return me
    Cp = P['lv'][level + 1]
    n = Cp['n'](b, rng) if callable(Cp['n']) else int(round(Cp['n'] * b.length * rng.uniform(0.85, 1.15)))
    roll = rng.uniform(0, 2 * math.pi)
    slots = []
    if Cp.get('whorl'):
        nw = max(1, int(b.length * (Cp['t1'] - Cp['t0']) / Cp['whorl']))
        for w in range(nw):
            tw = Cp['t0'] + (Cp['t1'] - Cp['t0']) * (w + 0.5 + rng.normal(0, 0.12)) / nw
            m = int(rng.integers(*Cp.get('per_whorl', (3, 6))))
            r0w = rng.uniform(0, 2 * math.pi)
            for j in range(m):
                slots.append((float(np.clip(tw + rng.normal(0, Cp.get('whorl_tj', 0.006)), Cp['t0'], 1)), r0w + 2 * math.pi * j / m + rng.normal(0, 0.35)))
    else:
        for k in range(max(n, 0)):
            roll += Cp.get('roll', 2.39996) + rng.normal(0, Cp.get('roll_var', 0.35))
            slots.append((Cp['t0'] + (Cp['t1'] - Cp['t0']) * (k + rng.uniform(0.15, 0.85)) / max(n, 1), roll))
    for tt, roll in slots:
        pos, tan, rpar = b.sample(tt)
        down = Cp['down'](tt, pos) if callable(Cp['down']) else Cp['down']
        down += rng.normal(0, Cp.get('down_var', 0.15))
        cd = _child_dir(tan, down, roll)
        if Cp.get('out', 0):
            ho = pos - P['axis']; ho[2] = 0
            cd = _norm(cd + _norm(ho) * Cp['out'])
        if 'zmin' in Cp:
            cd[2] = max(cd[2], Cp['zmin']); cd = _norm(cd)
        clen = Cp['len'](b, tt, pos, cd, rng) if callable(Cp['len']) else b.length * Cp['len']
        clen *= rng.uniform(*Cp.get('len_rand', (0.8, 1.15)))
        envf = env or P.get('env')
        if envf is not None:
            for _ in range(10):
                if envf(pos + cd * clen) <= 1.0:
                    break
                clen *= 0.84
        if clen < Cp.get('min_len', 0.05):
            continue
        cr = rpar * float(np.clip(Cp.get('rr', 0.7) * (clen / max(b.length, 1e-3)) ** Cp.get('rr_exp', 0.7),
                                  Cp.get('rr_min', 0.12), Cp.get('rr_max', 0.75)))
        cr = max(cr, Cp.get('rmin', 0.004))
        cph0 = float(b.phase(tt))
        cph1 = (b.ph1 + rng.normal(0, 0.55)) if level + 1 == 1 else (b.ph1 + rng.normal(0, 0.15))
        _grow(sk, P, rng, pos, cd, clen, cr, level + 1, me, cph0, cph1, lobe, env)
    return me


def _fill_gaps(sk, P, rng, bbox, shell=(0.55, 1.0), gap=1.3, from_levels=(1,), grow_level=2,
               iters=4, max_add=60, leaf_levels=(3, 2)):
    """Space-colonisation-lite: sample the crown envelope's outer shell, and for
    every sample farther than ``gap`` from foliage-bearing twigs grow a new
    branch toward it from the nearest scaffold limb. Fills the angular holes a
    pure recursive skeleton leaves, so crowns read as full domes with only
    small, natural gaps."""
    env = P['env']
    lo, hi = np.asarray(bbox[0], float), np.asarray(bbox[1], float)
    cand = lo + (hi - lo) * rng.random((5000, 3))
    ev = np.array([env(c) for c in cand])
    target = cand[(ev >= shell[0]) & (ev <= shell[1])]
    added = 0
    for it in range(iters):
        twig = [b.pts for b in sk.br if b.level in leaf_levels]
        if not twig:
            break
        tw = np.concatenate(twig)
        d = np.sqrt(((target[:, None, :] - tw[None, ::2, :]) ** 2).sum(-1)).min(1)
        order = np.argsort(-d)
        holes = [target[i] for i in order if d[i] > gap][:max(1, (max_add - added) // (iters - it))]
        if not holes:
            break
        src = [(bi, j) for bi, b in enumerate(sk.br) if b.level in from_levels for j in range(1, len(b.pts))]
        sp = np.array([sk.br[bi].pts[j] for bi, j in src])
        for h in holes:
            # skip holes already served by a branch added in this pass
            if added and np.min(np.linalg.norm(np.concatenate([b.pts for b in sk.br[-30:]]) - h, axis=1)) < gap * 0.8:
                continue
            k = int(np.argmin(np.linalg.norm(sp - h, axis=1) + 0.15 * np.abs(sp[:, 2] - h[2])))
            bi, j = src[k]
            b = sk.br[bi]
            q = b.pts[j]
            dv = h - q
            L = float(np.linalg.norm(dv))
            if L < 0.4:
                continue
            tt = b.cum[j] / max(b.length, 1e-6)
            r = float(b.rad[j]) * float(np.clip(0.65 * (L / max(b.length, 1e-3)) ** 0.6, 0.25, 0.6))
            _grow(sk, P, rng, q, dv / L, L * 0.95, max(r, 0.01), grow_level, bi, float(b.phase(tt)),
                  b.ph1 + rng.normal(0, 0.15), b.lobe if grow_level > 1 else -1)
            added += 1
            if added >= max_add:
                return added
    return added


# ---------------------------------------------------------------- envelopes
def _dome_env(cx, cy, zc, zb, ztop, R, lob, pexp=2.3):
    a1, a2, a3, f1, f2, f3 = lob

    def env(p):
        dx, dy = p[0] - cx, p[1] - cy
        az = math.atan2(dy, dx)
        Rl = R * (1 + a1 * math.sin(2 * az + f1) + a2 * math.sin(3 * az + f2) + a3 * math.sin(5 * az + f3))
        r = math.hypot(dx, dy) / Rl
        z = (p[2] - zc) / (ztop - zc) if p[2] >= zc else (zc - p[2]) / max(zc - zb, 0.3)
        return (r ** pexp + abs(z) ** pexp) ** (1 / pexp)
    return env


def _profile_env(cx, cy, zb, ztop, prof, R, lob=(0, 0, 0, 0, 0, 0)):
    """Envelope from a radius profile prof(hf) along height (conifers, columns)."""
    a1, a2, a3, f1, f2, f3 = lob

    def env(p):
        hf = (p[2] - zb) / (ztop - zb)
        if hf < -0.05 or hf > 1.0:
            return 2.0
        dx, dy = p[0] - cx, p[1] - cy
        az = math.atan2(dy, dx)
        Rl = R * max(prof(min(max(hf, 0), 1)), 1e-3) * (1 + a1 * math.sin(2 * az + f1) + a2 * math.sin(3 * az + f2) + a3 * math.sin(5 * az + f3))
        return math.hypot(dx, dy) / Rl
    return env


def _lobes(rng, amp=0.12):
    return (rng.uniform(0.5, 1) * amp, rng.uniform(0.4, 1) * amp * 0.8, rng.uniform(0.3, 1) * amp * 0.6,
            rng.uniform(0, 6.28), rng.uniform(0, 6.28), rng.uniform(0, 6.28))


def _pick_height(species, variant, rng):
    lo, hi = SPECIES[species]['height_range']
    base = [0.55, 0.88, 0.25][variant % 3]
    return lo + (hi - lo) * float(np.clip(base + rng.normal(0, 0.06), 0.05, 0.98))


# ---------------------------------------------------------------- species
def _sp_oak(variant, rng):
    H = _pick_height('coast_live_oak', variant, rng)
    R = H * (rng.uniform(0.60, 0.68) if variant % 3 != 2 else rng.uniform(0.72, 0.80))
    zb = rng.uniform(0.8, 1.3)
    lean = rng.uniform(0, 2 * math.pi); lean_amt = rng.uniform(0.3, 0.9)
    cx, cy = math.cos(lean) * lean_amt, math.sin(lean) * lean_amt
    zc = zb + (H - zb) * rng.uniform(0.32, 0.40)
    env = _dome_env(cx, cy, zc, zb, H, R, _lobes(rng, 0.13), pexp=2.6)
    stems = [1, 2, 1][variant % 3]
    fork = rng.uniform(1.6, 2.6) if variant % 3 != 2 else rng.uniform(1.0, 1.5)
    P = dict(env=env, axis=np.array([cx, cy, 0.0]), flare=0.55, flare_h=0.45, H=H, R=R,
             crown=(np.array([cx, cy, zc]), np.array([R, R, (H - zb) * 0.55])))
    P['lv'] = [
        dict(seg=0.45, gnarl=0.05, tip=0.75, trop=0.0),
        dict(n=0, whorl=50.0, per_whorl=(5, 8), whorl_tj=0.12, t0=0.55, t1=1.0, down=lambda t, p: rng.uniform(0.55, 0.95),
             down_var=0.12, len=lambda b, t, p, d, r: R * 1.25, seg=0.5, gnarl=0.09, trop=0.025,
             tip=0.25, rr=0.72, rr_exp=0.25, rr_min=0.45, rr_max=0.8, out=0.35, zmin=0.25, bend=0.05, max_seg=16),
        dict(n=1.7, t0=0.18, t1=1.0, down=lambda t, p: rng.uniform(0.6, 1.15), down_var=0.2,
             len=lambda b, t, p, d, r: (2.2 + 1.8 * (1 - t)) * (R / 6.0), seg=0.45, gnarl=0.10, trop=0.03,
             tip=0.25, rr=0.65, rr_exp=0.6, rr_min=0.25, rr_max=0.6, out=0.25, zmin=-0.35, lobe_here=True, min_len=0.6),
        dict(n=3.2, t0=0.12, t1=1.0, down=lambda t, p: rng.uniform(0.5, 1.1), down_var=0.2,
             len=lambda b, t, p, d, r: (0.9 + 0.7 * (1 - t)) * (R / 6.0), seg=0.35, gnarl=0.12, trop=0.06,
             tip=0.3, rr=0.6, rr_min=0.3, rr_max=0.6, zmin=-0.5, min_len=0.25),
    ]
    sk = _Skel()
    ph = rng.uniform(0, 2 * math.pi)
    r0 = 0.16 + 0.022 * H
    for s in range(stems):
        if stems == 1:
            d = _norm([cx * 0.08 + rng.normal(0, 0.06), cy * 0.08 + rng.normal(0, 0.06), 1])
            st = np.array([0, 0, -0.35])
            _grow(sk, P, rng, st, d, fork + 0.35, r0, 0, -1, ph, ph)
        else:
            a = lean + math.pi * s + rng.normal(0, 0.4)
            d = _norm([math.cos(a) * 0.38, math.sin(a) * 0.38, 1])
            st = np.array([math.cos(a) * 0.12, math.sin(a) * 0.12, -0.35])
            _grow(sk, P, rng, st, d, fork + 0.9, r0 * 0.78, 0, -1, ph, ph + rng.normal(0, 0.3))
    _fill_gaps(sk, P, rng, ((cx - R * 1.2, cy - R * 1.2, zb), (cx + R * 1.2, cy + R * 1.2, H)), gap=1.15 * R / 6.0,
               from_levels=(1, 2), grow_level=2, max_add=45)
    P.update(leaf_levels=(3, 2), leaf_t0={3: 0.0, 2: 0.55}, site_step=0.12, cards_near=2900,
             card_size=(1.05, 0.25), tiles=['oak_a', 'oak_b', 'oak_a', 'oak_b', 'oak_c'],
             mass_tiles=['m_oak_a', 'm_oak_b', 'm_oak_c'], orient=dict(along=0.6, out=0.8, up=0.5, rand=0.45, n_out=1.7, **CARD_SHELL),
             wood={'near': (2, 0.0), 'mid': (2, 0.035), 'far': (1, 0.12)},
             tone_leaf=(1.0, 1.0, 1.0), tone_bark=(0.95, 0.92, 0.9), bend=0.26)
    return sk, P


def _sp_street(variant, rng):
    H = _pick_height('street_tree', variant, rng)
    zb = rng.uniform(1.6, 2.2)
    R = (H - zb) * rng.uniform(0.62, 0.72)
    cx, cy = rng.normal(0, 0.45), rng.normal(0, 0.45)
    zc = zb + (H - zb) * rng.uniform(0.40, 0.48)
    env = _dome_env(cx, cy, zc, zb, H, R, _lobes(rng, 0.17), pexp=2.2)
    P = dict(env=env, axis=np.array([cx, cy, 0.0]), flare=0.35, flare_h=0.3, H=H, R=R,
             crown=(np.array([cx, cy, zc]), np.array([R, R, (H - zb) * 0.5])))
    P['lv'] = [
        dict(seg=0.6, gnarl=0.025, tip=0.35, trop=0.0, max_seg=14),
        dict(n=lambda b, r: int(r.integers(6, 9)), t0=0.26, t1=0.9, down=lambda t, p: 1.15 - 0.55 * t, down_var=0.18,
             len=lambda b, t, p, d, r: (H - zb) * 0.75, seg=0.5, gnarl=0.06, trop=0.03, tip=0.25,
             rr=0.6, rr_exp=0.4, rr_min=0.35, rr_max=0.65, out=0.15, zmin=0.15),
        dict(n=2.2, t0=0.2, t1=1.0, down=lambda t, p: rng.uniform(0.6, 1.0), down_var=0.15,
             len=lambda b, t, p, d, r: (1.4 + 1.0 * (1 - t)) * (R / 3.4), seg=0.4, gnarl=0.09, trop=0.04,
             tip=0.25, rr=0.6, rr_min=0.25, rr_max=0.6, zmin=-0.3, lobe_here=True, min_len=0.4),
        dict(n=3.4, t0=0.15, t1=1.0, down=lambda t, p: rng.uniform(0.5, 1.0), down_var=0.2,
             len=lambda b, t, p, d, r: (0.6 + 0.5 * (1 - t)) * (R / 3.4), seg=0.3, gnarl=0.1, trop=0.05,
             tip=0.3, rr=0.6, rr_min=0.3, rr_max=0.6, zmin=-0.4, min_len=0.2),
    ]
    sk = _Skel()
    ph = rng.uniform(0, 2 * math.pi)
    d = _norm([cx * 0.05, cy * 0.05, 1])
    _grow(sk, P, rng, np.array([0, 0, -0.3]), d, H * 0.7 + 0.3, 0.12 + 0.012 * H, 0, -1, ph, ph)
    _fill_gaps(sk, P, rng, ((cx - R * 1.2, cy - R * 1.2, zb), (cx + R * 1.2, cy + R * 1.2, H)), gap=0.9,
               shell=(0.5, 1.0), from_levels=(1, 2), grow_level=2, max_add=40)
    P.update(leaf_levels=(3, 2), leaf_t0={3: 0.0, 2: 0.5}, site_step=0.08, cards_near=2700,
             card_size=(0.95, 0.22), tiles=['broad_a', 'broad_b', 'broad_a'] if variant % 2 == 0 else ['broad_b', 'broad_b', 'broad_a'],
             mass_tiles=['m_broad', 'm_broad_b'], orient=dict(along=0.6, out=0.7, up=0.6, rand=0.5, n_out=1.7, **CARD_SHELL),
             wood={'near': (2, 0.0), 'mid': (2, 0.03), 'far': (1, 0.08)},
             tone_leaf=(1.0, 1.0, 1.0) if variant % 2 == 0 else (1.05, 1.0, 0.92), tone_bark=(0.85, 0.85, 0.85), bend=0.22)
    return sk, P


def _sp_pine(variant, rng):
    """Monterey pine: short clear bole, dense whorls of limbs whose outer halves
    carry upturned needle tufts, so the crown reads as stacked dark pads with
    sky gaps between them (not a broadleaf dome, not a bare pole with a mop)."""
    H = _pick_height('monterey_pine', variant, rng)
    zb = H * rng.uniform(0.17, 0.24)
    R = H * rng.uniform(0.40, 0.46)
    flat = variant % 2 == 1

    tiers = rng.uniform(2.6, 3.6); tph = rng.uniform(0, 6.28)

    def prof(hf):
        top = (1 - hf) ** (0.32 if flat else 0.55)
        bot = min(1.0, (hf + 0.25) / 0.45)
        tier = 1 + 0.20 * math.sin(hf * 2 * math.pi * tiers + tph)   # stacked foliage pads
        return max(top * bot * tier, 0.06)
    lob = _lobes(rng, 0.24)
    lean = rng.uniform(0, 6.28)
    cx, cy = math.cos(lean) * 0.4, math.sin(lean) * 0.4
    env = _profile_env(cx, cy, zb, H, prof, R, lob)
    P = dict(env=env, axis=np.array([cx, cy, 0.0]), flare=0.3, flare_h=0.4, H=H, R=R,
             crown=(np.array([cx, cy, zb + (H - zb) * 0.45]), np.array([R * 0.9, R * 0.9, (H - zb) * 0.55])))

    def l1_len(b, t, p, d, r):
        hf = (p[2] - zb) / (H - zb)
        return R * prof(np.clip(hf, 0, 1)) * 1.1 / max(math.hypot(d[0], d[1]), 0.35)

    def l1_down(t, p):
        hf = np.clip((p[2] - zb) / (H - zb), 0, 1)
        return math.radians(98 - 38 * hf)
    P['lv'] = [
        dict(seg=0.8, gnarl=0.035, tip=0.08, trop=0.0, max_seg=20),
        dict(n=0, whorl=0.95, per_whorl=(4, 7), t0=zb / H, t1=0.97, down=l1_down, down_var=0.16,
             len=l1_len, seg=0.6, gnarl=0.08, trop=0.09, tip=0.2, bend=0.05,
             rr=0.45, rr_exp=0.5, rr_min=0.12, rr_max=0.32, lobe_here=True, min_len=0.5, len_rand=(0.55, 1.15)),
        dict(n=3.6, t0=0.25, t1=1.0, down=lambda t, p: rng.uniform(0.5, 1.0), down_var=0.15, roll=math.pi, roll_var=0.7,
             len=lambda b, t, p, d, r: (0.6 + 0.8 * (1 - t)) * (R / 5.0), seg=0.35, gnarl=0.1, trop=0.22,
             tip=0.3, rr=0.6, rr_min=0.3, rr_max=0.6, zmin=-0.05, min_len=0.25),
    ]
    sk = _Skel()
    ph = rng.uniform(0, 6.28)
    d = _norm([cx / H * 1.5, cy / H * 1.5, 1])
    _grow(sk, P, rng, np.array([0, 0, -0.4]), d, H + 0.4, 0.18 + 0.02 * H, 0, -1, ph, ph)
    P.update(leaf_levels=(2, 1), leaf_t0={2: 0.15, 1: 0.55}, site_step=0.045, cards_near=2900,
             card_size=(1.25, 0.2), tiles=['pine_a', 'pine_b', 'pine_a'],
             mid_mass=0.42, mid_mass_outer=True, mid_scale=1.0, far_scale=3.3, far_min=0.34, far_lobes=22,
             mass_tiles=['m_pine', 'm_pine_b'], orient=dict(along=1.0, out=0.6, up=0.45, rand=0.35, n_out=1.2, n_up=0.7, n_rand=0.6),
             wood={'near': (1, 0.0), 'mid': (1, 0.05), 'far': (0, 0.0)},
             tone_leaf=(0.92, 0.97, 0.98), tone_bark=(0.80, 0.74, 0.70), bend=0.33, glow=0.5)   # conifers stay darker green
    return sk, P


def _sp_cypress(variant, rng):
    H = _pick_height('italian_cypress', variant, rng)
    R = rng.uniform(0.85, 1.05) * (1.0 if variant % 2 == 0 else 1.15)
    zb = 0.25

    def prof(hf):
        bot = min(1.0, (hf + 0.05) / 0.14) ** 0.5
        top = min(1.0, (1 - hf) / 0.38) ** 0.8
        return max(bot * top * (1 - 0.12 * hf), 0.04)
    env = _profile_env(0, 0, zb, H, prof, R, _lobes(rng, 0.08))
    P = dict(env=env, axis=np.zeros(3), flare=0.2, flare_h=0.3, H=H, R=R,
             crown=(np.array([0, 0, H * 0.45]), np.array([R, R, H * 0.55])))

    def l1_len(b, t, p, d, r):
        hf = np.clip((p[2] - zb) / (H - zb), 0, 1)
        return R * prof(hf) * 1.1 / max(math.hypot(d[0], d[1]), 0.2)
    P['lv'] = [
        dict(seg=0.8, gnarl=0.012, tip=0.1, trop=0.0, max_seg=16),
        dict(n=lambda b, r: int(H * 14), t0=0.03, t1=0.97, down=lambda t, p: rng.uniform(0.28, 0.45), down_var=0.06,
             len=l1_len, seg=0.5, gnarl=0.04, trop=0.05, tip=0.3, rr=0.5, rr_min=0.15, rr_max=0.3, min_len=0.2,
             len_rand=(0.75, 1.1)),
    ]
    sk = _Skel()
    ph = rng.uniform(0, 6.28)
    _grow(sk, P, rng, np.array([0, 0, -0.3]), np.array([rng.normal(0, 0.01), rng.normal(0, 0.01), 1]), H * 0.96 + 0.3,
          0.10 + 0.008 * H, 0, -1, ph, ph)
    # lobes: height bands x azimuth sectors
    for b in sk.br:
        if b.level == 1:
            p = b.pts[-1]
            b.lobe = int((p[2] / 0.9)) * 4 + int(((math.atan2(p[1], p[0]) + math.pi) / (2 * math.pi)) * 4) % 4
    sk.nlobe = max(b.lobe for b in sk.br) + 1
    P.update(leaf_levels=(1,), leaf_t0={1: 0.1}, site_step=0.05, cards_near=2700,
             card_size=(0.62, 0.15), tiles=['cypress_a', 'cypress_b'], mass_tiles=['m_cypress'],
             orient=dict(along=1.0, out=0.25, up=1.0, rand=0.25, n_out=2.6),
             wood={'near': (1, 0.0), 'mid': (0, 0.0), 'far': (0, 0.0)},
             tone_leaf=(0.95, 1.0, 1.0), tone_bark=(0.85, 0.82, 0.8), bend=0.2, glow=0.5)
    return sk, P


def _sp_shrub_generic(species, variant, rng, H, R, nst, tiles, mass, card, cards, flat=1.0, open_=False,
                      tone=(1, 1, 1), stem_r=0.022):
    zc = H * 0.38
    env = _dome_env(0, 0, zc * flat, -0.2, H, R, _lobes(rng, 0.14), pexp=2.2)
    P = dict(env=env, axis=np.zeros(3), H=H, R=R, crown=(np.array([0, 0, H * 0.42]), np.array([R, R, H * 0.6])))
    P['lv'] = [
        dict(seg=max(0.15, H / 5), gnarl=0.12, tip=0.3, trop=0.05, bend=0.2, lobe_here=True),
        dict(n=lambda b, r: int(b.length * (9 if not open_ else 5)), t0=0.08 if not open_ else 0.3, t1=1.0, down=lambda t, p: rng.uniform(0.45, 0.9),
             down_var=0.15, len=lambda b, t, p, d, r: (0.25 + 0.35 * (1 - t)) * H, seg=max(0.1, H / 8), gnarl=0.15,
             trop=0.1, tip=0.35, rr=0.6, rr_min=0.3, rr_max=0.6, zmin=-0.2, min_len=0.08, rmin=0.003),
    ]
    sk = _Skel()
    ph = rng.uniform(0, 6.28)
    for s in range(nst):
        a = rng.uniform(0, 6.28)
        tilt = rng.uniform(0.05, 0.75 if not open_ else 0.35)
        d = _norm([math.cos(a) * math.sin(tilt), math.sin(a) * math.sin(tilt), math.cos(tilt)])
        st = np.array([math.cos(a) * rng.uniform(0, 0.12) * R, math.sin(a) * rng.uniform(0, 0.12) * R, -0.08])
        ln = H * rng.uniform(0.75, 1.05) / max(d[2], 0.45)
        for _ in range(10):
            if env(st + d * ln) <= 1:
                break
            ln *= 0.88
        _grow(sk, P, rng, st, d, ln, stem_r * rng.uniform(0.7, 1.2), 0, -1, ph, ph + rng.normal(0, 0.6))
    P.update(leaf_levels=(1, 0), leaf_t0={1: 0.0, 0: 0.2}, site_step=0.04 if not open_ else 0.05,
             cards_near=cards, card_size=card, tiles=tiles, mass_tiles=mass,
             orient=dict(along=0.7, out=0.7, up=0.6, rand=0.5, n_out=1.8),
             wood={'near': (1, 0.004), 'mid': (0, 0.008), 'far': (-1, 0.0)},
             tone_leaf=tone, tone_bark=(0.9, 0.88, 0.85), bend=float(np.clip(0.035 * H, 0.03, 0.08)))
    return sk, P


def _sp_chaparral(variant, rng):
    H = _pick_height('chaparral_shrub', variant, rng)
    R = H * rng.uniform(0.75, 0.95)
    tiles = [['shrub_a'], ['shrub_a', 'shrub_b'], ['shrub_b']][variant % 3]
    mass = [['m_shrub'], ['m_shrub', 'm_chamise'], ['m_chamise']][variant % 3]
    tone = [(1, 1, 1), (1.04, 1.0, 0.95), (1.08, 1.0, 0.9)][variant % 3]
    return _sp_shrub_generic('chaparral_shrub', variant, rng, H, R, int(rng.integers(9, 15)), tiles, mass,
                             (0.42 * min(1.0, H / 1.4), 0.1), 1000, tone=tone, stem_r=0.018)


def _sp_yard(variant, rng):
    H = _pick_height('yard_shrub', variant, rng)
    R = H * (rng.uniform(0.7, 0.85) if variant % 2 == 0 else rng.uniform(0.45, 0.55))
    return _sp_shrub_generic('yard_shrub', variant, rng, H, R, int(rng.integers(10, 16)), ['yard_a'], ['m_yard'],
                             (0.45 * min(1.0, H / 1.6), 0.1), 1050, tone=(1, 1, 1), stem_r=0.022)


def _sp_sapling(variant, rng):
    H = _pick_height('scrub_sapling', variant, rng)
    R = H * rng.uniform(0.35, 0.5)
    sk, P = _sp_shrub_generic('scrub_sapling', variant, rng, H, R, int(rng.integers(1, 4)), ['sapling_a'], ['m_sapling'],
                              (0.46 * min(1.0, H / 1.2), 0.1), 170 + 50 * variant, open_=True,
                              tone=(1.0, 1.0, 1.0), stem_r=0.011)
    P['leaf_t0'] = {1: 0.35, 0: 0.6}
    P['wood'] = {'near': (1, 0.0), 'mid': (1, 0.004), 'far': (0, 0.0)}
    return sk, P


_BUILDERS = {'coast_live_oak': _sp_oak, 'street_tree': _sp_street, 'monterey_pine': _sp_pine,
             'italian_cypress': _sp_cypress, 'chaparral_shrub': _sp_chaparral, 'yard_shrub': _sp_yard,
             'scrub_sapling': _sp_sapling}
_SKEL_CACHE: dict = {}


def _skeleton(species, variant, seed):
    key = (species, variant, seed)
    if key not in _SKEL_CACHE:
        rng = np.random.default_rng(_seed(species, variant, seed, 'skel'))
        sk, P = _BUILDERS[species](variant, rng)
        sites = _card_sites(sk, P, np.random.default_rng(_seed(species, variant, seed, 'cards')))
        # fit the finished plant (cards included) to its target height
        top = max(float(sites['all_pos'][:, 2].max()) + P['card_size'][0] * 0.75,
                  max(float(b.pts[:, 2].max()) for b in sk.br))
        f = P['H'] / top
        for b in sk.br:
            b.pts *= f; b.rad *= f; b.cum *= f; b.length *= f
        for k in ('pos', 'all_pos'):
            sites[k] = sites[k] * f
        P['card_size'] = (P['card_size'][0] * f, P['card_size'][1])
        P['axis'] = P['axis'] * f
        _SKEL_CACHE[key] = (sk, P, sites)
    return _SKEL_CACHE[key]


# ============================================================================ geometry
def _card_sites(sk, P, rng):
    """Leaf-card attachment sites along terminal branches."""
    pos, tan, lobe, ph, rad = [], [], [], [], []
    step = P['site_step']
    for b in sk.br:
        if b.level not in P['leaf_levels']:
            continue
        t0 = P['leaf_t0'].get(b.level, 0.0)
        span = (1 - t0) * b.length
        n = max(1, int(span / step))
        ts = t0 + (1 - t0) * (np.arange(n) + rng.uniform(0.1, 0.9, n)) / n
        for t in ts:
            p, tg, r = b.sample(t)
            pos.append(p); tan.append(tg); lobe.append(b.lobe); ph.append(float(b.phase(t))); rad.append(r)
    pos = np.array(pos); tan = np.array(tan); lobe = np.array(lobe); ph = np.array(ph)
    idx = np.arange(len(pos))
    if len(idx) > P['cards_near']:
        # favour the outer shell: interior cards are mostly hidden and only add occlusion
        lo = np.percentile(pos, 3, axis=0); hi = np.percentile(pos, 97, axis=0)
        rho = np.linalg.norm((pos - (lo + hi) / 2) / np.maximum((hi - lo) / 2, 0.1), axis=1)
        w = 0.25 + np.clip(rho, 0, 1.2) ** 2
        idx = np.sort(rng.choice(len(idx), P['cards_near'], replace=False, p=w / w.sum()))
    return dict(pos=pos[idx], tan=tan[idx], lobe=lobe[idx], phase=ph[idx], all_pos=pos)


def _crown_frame(P, sites):
    """Crown centre (placed low) and radii from the card cloud."""
    p = sites['all_pos']
    lo = np.percentile(p, 3, axis=0); hi = np.percentile(p, 97, axis=0)
    ctr = (lo + hi) / 2
    rad = np.maximum((hi - lo) / 2, 0.15)
    ctr_low = ctr.copy(); ctr_low[2] -= rad[2] * 0.35
    return ctr, rad, ctr_low


def _foliage_normals(pts, card_n, lobe_ctr, ctr_low, rad, w=(0.52, 0.33, 0.15)):
    g = (pts - ctr_low) / (rad ** 2)
    g = _norm(g)
    l = _norm(pts - lobe_ctr)
    n = _norm(w[0] * g + w[1] * l + w[2] * card_n)
    return n


class _Parts:
    """Accumulates vertices / quads for one mesh."""

    def __init__(self):
        self.v, self.n, self.uv, self.f, self.mat = [], [], [], [], []
        self.tint, self.bend, self.ph, self.fa, self.fp = [], [], [], [], []
        self.nv = 0

    def add(self, v, n, uv, quads, mat, tint, bend, ph, fa, fp):
        k = len(v)
        self.v.append(v); self.n.append(n); self.uv.append(uv)
        self.f.append(np.asarray(quads, np.int64) + self.nv); self.mat.append(np.full(len(quads), mat))
        for lst, val, dim in ((self.tint, tint, 4), (self.bend, bend, 1), (self.ph, ph, 1), (self.fa, fa, 1), (self.fp, fp, 1)):
            a = np.asarray(val, np.float64)
            lst.append(np.broadcast_to(a, (k, dim) if dim > 1 else (k,)).copy())
        self.nv += k

    def cat(self):
        return {k: np.concatenate(getattr(self, k)) for k in ('v', 'n', 'uv', 'f', 'mat', 'tint', 'bend', 'ph', 'fa', 'fp')}


def _sides_for(r, lod):
    if lod == 'near':
        return 10 if r > 0.25 else 8 if r > 0.12 else 6 if r > 0.05 else 4 if r > 0.018 else 3
    if lod == 'mid':
        return 6 if r > 0.15 else 4 if r > 0.05 else 3
    return 5 if r > 0.15 else 3


def _wind_bend(z, P):
    hf = np.clip(np.asarray(z) / max(P['H'], 0.1), 0, 1.0)   # card corners above H stay at the top value
    return P['bend'] * hf ** 2


def _add_wood(parts, sk, P, lod, rng, lv_r=None):
    max_lv, min_r = lv_r or P['wood'][lod]
    tone = np.array([*P['tone_bark'], 1.0])
    for bi, b in enumerate(sk.br):
        if b.level > max_lv or b.rad[0] < min_r:
            continue
        pts, rad = b.pts, b.rad
        if lod == 'mid' and len(pts) > 3:
            keep = np.unique(np.r_[np.arange(0, len(pts), 2), len(pts) - 1]); pts, rad = pts[keep], rad[keep]
        elif lod == 'far':
            if b.level == 0:   # the crown hides the upper trunk; cut it so no leader pokes through the far cards
                zcut = 0.62 * P['H']
                if pts[-1, 2] > zcut:
                    i = int(np.searchsorted(pts[:, 2], zcut))
                    if 1 <= i < len(pts):
                        f = (zcut - pts[i - 1, 2]) / max(pts[i, 2] - pts[i - 1, 2], 1e-6)
                        pts = np.vstack([pts[:i], pts[i - 1] + (pts[i] - pts[i - 1]) * f])
                        rad = np.r_[rad[:i], rad[i - 1] + (rad[i] - rad[i - 1]) * f]
            keep = np.unique(np.linspace(0, len(pts) - 1, 3 if b.level == 0 else 2).astype(int)); pts, rad = pts[keep], rad[keep]
        S = _sides_for(rad[0], lod)
        m = len(pts)
        T = np.zeros_like(pts)
        T[1:-1] = _norm(pts[2:] - pts[:-2]); T[0] = _norm(pts[1] - pts[0]); T[-1] = _norm(pts[-1] - pts[-2])
        N = np.zeros_like(pts)
        ref = np.cross(T[0], _Z)
        if np.linalg.norm(ref) < 1e-4:
            ref = np.array([1.0, 0, 0])
        N[0] = _norm(np.cross(ref, T[0]))
        for i in range(1, m):
            nn = N[i - 1] - np.dot(N[i - 1], T[i]) * T[i]
            N[i] = _norm(nn) if np.linalg.norm(nn) > 1e-6 else N[i - 1]
        B = np.cross(T, N)
        th = np.linspace(0, 2 * math.pi, S + 1)
        ct, st = np.cos(th), np.sin(th)
        radial = ct[None, :, None] * N[:, None, :] + st[None, :, None] * B[:, None, :]   # (m, S+1, 3)
        rr = rad[:, None].repeat(S + 1, 1)
        if b.level == 0 and P.get('flare', 0) > 0:   # buttress lobes near the ground
            z = pts[:, 2] - pts[0, 2]
            lobe_amp = 0.16 * np.exp(-np.maximum(z - 0.3, 0) / 0.6)
            ph = rng.uniform(0, 6.28)
            rr = rr * (1 + lobe_amp[:, None] * np.sin(3 * th[None, :] + ph) + 0.05 * np.sin(7 * th[None, :] + 2 * ph))
        # bark knobbles along trunk / limbs
        if b.level <= 1:
            rr = rr * (1 + 0.04 * np.sin(np.arange(m)[:, None] * 1.7 + th[None, :] * 2 + bi))
        V = pts[:, None, :] + radial * rr[..., None]
        reps = max(1, int(round(2 * math.pi * rad[0] / BARK_TILE_M[0])))
        u = (th / (2 * math.pi)) * reps + rng.uniform(0, 1)
        cum = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        v = cum / BARK_TILE_M[1] + rng.uniform(0, 1)
        UV = np.stack(np.broadcast_arrays(u[None, :], v[:, None]), -1)
        ii, jj = np.meshgrid(np.arange(m - 1), np.arange(S), indexing='ij')
        a = ii * (S + 1) + jj
        quads = np.stack([a, a + 1, a + S + 2, a + S + 1], -1).reshape(-1, 4)
        Vf = V.reshape(-1, 3)
        tval = tone * np.array([*(rng.uniform(0.92, 1.06) * np.ones(3)), 1.0])
        tvals = np.clip(np.broadcast_to(tval, (len(Vf), 4)).copy(), 0.0, 1.0)
        # darker, damp base of trunks
        if b.level == 0:
            zz = Vf[:, 2]
            tvals[:, :3] = np.maximum(tvals[:, :3] * (0.75 + 0.25 * _smooth01(zz / 0.8))[:, None], 0.6)
        ph_v = np.repeat(b.phase(cum / max(cum[-1], 1e-6)), S + 1)
        parts.add(Vf, radial.reshape(-1, 3), UV.reshape(-1, 2), quads, 0, tvals,
                  _wind_bend(Vf[:, 2], P), ph_v, 0.0, 0.0)


def _card_quads(base, upv, nrm, size, anchor_bottom=True):
    """Corners (k,4,3) of square cards. Winding gives geometric normal = nrm."""
    right = np.cross(upv, nrm)
    s = size[:, None]
    b0 = base - upv * s * (0.06 if anchor_bottom else 0.5)
    c0 = b0 - right * s * 0.5; c1 = b0 + right * s * 0.5
    c2 = c1 + upv * s; c3 = c0 + upv * s
    return np.stack([c0, c1, c2, c3], 1)


def _orient(rng, pos, tan, P, ctr, rad, k):
    """Card frames: normal close to the crown's outward direction (so the front
    face, and its un-flipped custom normal, is what an outside viewer sees),
    card 'up' = twig direction projected into the card plane."""
    o = P['orient']
    outw = _norm((pos - ctr) / rad ** 2)
    noise = rng.normal(0, o.get('n_rand', 1.0), (k, 3))
    # shell cards lie closer to the crown surface (facing out): a tilted card at the rim or top
    # shows its back half the time, and a back face flips the crown shading normal into the
    # crown (Cycles and three.js double-sided alike), which reads as dark speckle and dark rims.
    # Interior cards keep their full random tilt (volume seen through the gaps).
    sh = o.get('n_rand_shell', 1.0)
    shell = _smooth01((np.linalg.norm((pos - ctr) / rad, axis=1) - 0.45) / 0.4)
    if sh != 1.0:
        noise = noise * (1.0 - (1.0 - sh) * shell)[:, None]
    # crown cap: every viewer here is on the ground, below the crown tops, so an up-facing
    # cap card shows its back (normal flipped downward: a dark crest). Cap cards face out
    # and slightly down instead; their crown shading normal still points up (lit tops).
    face = outw
    if o.get('cap') is not None:
        cap = _smooth01((outw[:, 2] - o['cap']) / 0.35)
        face = _norm(outw - _Z * (outw[:, 2] * (1.0 + o.get('cap_down', 0.2)) * cap)[:, None])
    nrm = _norm(face * o['n_out'] + _Z * o.get('n_up', 0.0) + noise)
    nrm[np.sum(nrm * (face + _Z * o.get('n_up', 0.0)), 1) < 0] *= -1
    up_raw = tan * o['along'] + outw * o['out'] + _Z * o['up'] + rng.normal(0, o['rand'], (k, 3))
    up = up_raw - np.sum(up_raw * nrm, 1, keepdims=True) * nrm
    bad = np.linalg.norm(up, axis=1) < 1e-3
    if bad.any():
        up[bad] = np.cross(nrm[bad], [1.0, 0, 0])
    up = _norm(up)
    if o.get('spin', 0.0):
        # in-plane twist of shell cards: surface-hugging cards otherwise all point 'up' along
        # the crown and read as combed streaks. Own generator: the main stream is unchanged.
        g = np.random.default_rng([k, int(1000 * float(np.abs(pos).sum())) % (2 ** 31)])
        a = g.normal(0, o['spin'], k) * shell
        up = _norm(up * np.cos(a)[:, None] + np.cross(nrm, up) * np.sin(a)[:, None])
    return up, nrm, outw


def _add_cards(parts, sk, P, sites, lod, rng, ctr, rad, ctr_low, card_budget=10 ** 9):
    pos, tan, lobe, ph = sites['pos'], sites['tan'], sites['lobe'], sites['phase']
    # lobe centres for local shading
    nl = max(int(lobe.max()) + 1, 1)
    lc = np.zeros((nl, 3)); cnt = np.zeros(nl)
    np.add.at(lc, lobe, pos); np.add.at(cnt, lobe, 1)
    lc = lc / np.maximum(cnt, 1)[:, None]
    tiles = P['tiles']; mass = P['mass_tiles']
    if lod == 'near':
        if len(pos) > card_budget:
            sel = np.sort(rng.choice(len(pos), card_budget, replace=False))
            pos, tan, lobe, ph = pos[sel], tan[sel], lobe[sel], ph[sel]
        k = len(pos)
        size = P['card_size'][0] * (1 + rng.normal(0, P['card_size'][1], k))
        size = np.clip(size, P['card_size'][0] * 0.55, P['card_size'][0] * 1.6)
        up, nrm, outw = _orient(rng, pos, tan, P, ctr, rad, k)
        tile_idx = rng.integers(0, len(tiles), k); tnames = [tiles[i] for i in tile_idx]
        corners = _card_quads(pos, up, nrm, size, True)
        lobe_ctr = lc[lobe]
        fa = rng.uniform(0.022, 0.04, k)
    elif lod == 'mid':
        n_mid = min(P['cards_mid'], card_budget)
        sel = np.sort(rng.choice(len(pos), min(n_mid, len(pos)), replace=False))
        k = len(sel)
        scale = math.sqrt(len(pos) / k) * P.get('mid_scale', 0.78)
        size = P['card_size'][0] * scale * np.clip(1 + rng.normal(0, 0.18, k), 0.6, 1.5)
        p = pos[sel]
        # pull mid cards slightly inward so their planes stay inside the crown
        p = p - (p - ctr) * 0.04
        up, nrm, outw = _orient(rng, p, tan[sel], P, ctr, rad, k)
        rho_m = np.linalg.norm((p - ctr) / rad, axis=1)
        use_mass = (rng.random(k) < P.get('mid_mass', 0.3) * 2.2) & ((rho_m < 0.78) | P.get('mid_mass_outer', False))
        tnames = [mass[rng.integers(len(mass))] if um else tiles[rng.integers(len(tiles))] for um in use_mass]
        anchor = np.where(use_mass, 0.5, 0.3)   # centre-ish anchor: bigger mid cards must not grow the silhouette
        right = np.cross(up, nrm); s = size[:, None]
        b0 = p - up * s * anchor[:, None]
        corners = np.stack([b0 - right * s / 2, b0 + right * s / 2, b0 + right * s / 2 + up * s, b0 - right * s / 2 + up * s], 1)
        lobe_ctr = lc[lobe[sel]]; ph = ph[sel]
        fa = rng.uniform(0.02, 0.035, k)
    else:  # far: k-means lobes, few large mass cards
        per = P['far_cards_per']
        K = max(2, min(P['far_lobes'], card_budget // per - 1, len(pos)))
        pts = pos
        cidx = rng.choice(len(pts), K, replace=False)
        cen = pts[cidx].copy()
        for _ in range(10):
            d = ((pts[:, None, :] - cen[None]) ** 2).sum(-1)
            asg = d.argmin(1)
            for j in range(K):
                m = asg == j
                if m.any():
                    cen[j] = pts[m].mean(0)
        rms = np.array([math.sqrt(((pts[asg == j] - cen[j]) ** 2).sum(1).mean()) if (asg == j).any() else 0.3 for j in range(K)])
        # one extra core lobe at the crown centre: fills the see-through hole a ring of
        # shell lobes can leave (open shrubs, hollow domes) and keeps far crowns opaque
        cen = np.vstack([cen, ctr[None]]); rms = np.r_[rms, 0.42 * float(np.mean(rad))]; K += 1
        k = K * per
        cpos = np.repeat(cen, per, 0) + rng.normal(0, 1, (k, 3)) * np.repeat(rms, per)[:, None] * 0.15
        cpos = cpos - (cpos - ctr) * 0.06
        size = np.maximum(np.repeat(rms, per) * P.get('far_scale', 3.0), max(rad[0], rad[1]) * P.get('far_min', 0.32)) * np.clip(1 + rng.normal(0, 0.15, k), 0.7, 1.3)
        # calibrate the far silhouette to the near one: the leafy blob of a mass tile
        # fills ~62% of its card, so match blob extents (not card extents) to the
        # near crown's width, top (plant height) and crown base
        blob = 0.31 * size
        cxy = ctr[:2]
        cs = P['card_size'][0]
        r_near = float(np.percentile(np.linalg.norm(pos[:, :2] - cxy, axis=1), 99)) + 0.45 * cs
        zb_n = float(np.percentile(pos[:, 2], 1)) - 0.1 * cs
        zt_n = P['H']
        for _ in range(4):
            off = cpos[:, :2] - cxy
            r_far = float(np.percentile(np.linalg.norm(off, axis=1) + blob, 99))
            cpos[:, :2] = cxy + off * float(np.clip((r_near - blob.mean()) / max(r_far - blob.mean(), 1e-3), 0.6, 1.6))
            zb_f = float((cpos[:, 2] - blob).min()); zt_f = float((cpos[:, 2] + blob).max())
            kz = (zt_n - zb_n) / max(zt_f - zb_f, 1e-3)
            cpos[:, 2] = zb_n + (cpos[:, 2] - blob - zb_f) * kz + blob
        cpos[:, 2] = np.clip(cpos[:, 2], zb_n + blob, zt_n - blob)
        # per lobe, three mutually perpendicular cards in a random orientation (a
        # 'tri-plane' volume card): any view direction sees one of them at >= 55 deg
        # from edge-on, so there is no systematic vertical streaking as with crossed
        # vertical billboards, and the lobes' random tilts break up the silhouette.
        # Each card's front faces the crown's outside.
        nrm = np.zeros((k, 3))
        for j in range(K):
            q, _r = np.linalg.qr(rng.normal(size=(3, 3)))
            nrm[j * per:(j + 1) * per] = q.T[np.arange(per) % 3]
        outw = _norm((cpos - ctr) / rad ** 2)
        nrm[np.sum(nrm * outw, 1) < 0] *= -1
        up_raw = np.where(np.abs(nrm[:, 2:3]) > 0.92, outw, _Z[None, :]) + rng.normal(0, 0.1, (k, 3))
        up = _norm(up_raw - np.sum(up_raw * nrm, 1, keepdims=True) * nrm)
        right = np.cross(up, nrm); s = size[:, None]
        b0 = cpos - up * s * 0.5
        corners = np.stack([b0 - right * s / 2, b0 + right * s / 2, b0 + right * s / 2 + up * s, b0 - right * s / 2 + up * s], 1)
        tnames = [mass[rng.integers(len(mass))] for _ in range(k)]
        lobe_ctr = np.repeat(cen, per, 0)
        ph = np.repeat(np.array([ph[asg == j].mean() if (asg == j).any() else ph.mean() for j in range(K)]), per)
        fa = np.zeros(k)
    # ---- keep mid cards inside the near crown's horizontal extent: enlarged mid cards at the
    # rim otherwise widen the silhouette (floating cards, LOD pop at the near/mid switch)
    if lod == 'mid':
        cxy = ctr[:2]
        r_lim = float(np.percentile(np.linalg.norm(pos[:, :2] - cxy, axis=1), 99)) + 0.5 * P['card_size'][0]
        rr = np.linalg.norm(corners[:, :, :2] - cxy, axis=2).max(1)
        excess = np.maximum(rr - (r_lim + 0.12 * size), 0.0)
        cc = corners.mean(1)[:, :2] - cxy
        dirn = cc / np.maximum(np.linalg.norm(cc, axis=1, keepdims=True), 1e-6)
        corners = corners.copy(); corners[:, :, :2] -= (dirn * excess[:, None])[:, None, :]
    # ---- keep near/mid inside the plant's height (big mid cards would poke above the crown);
    # far cards are already placed by their visible blob, whose transparent margin may overhang
    if lod != 'far':
        excess = np.maximum(corners[:, :, 2].max(1) - P['H'], 0.0)
        corners = corners.copy(); corners[:, :, 2] -= excess[:, None]
    # ---- per-vertex data
    k = corners.shape[0]
    V = corners.reshape(-1, 3)
    card_n = np.repeat(nrm, 4, 0)
    # v3: mostly crown-shaped normals; per-card normals made the mid crowns read as faceted planes
    N = _foliage_normals(V, card_n, np.repeat(lobe_ctr, 4, 0), ctr_low, rad, w=FOLIAGE_NORMAL_W)
    uv = np.zeros((k, 4, 2))
    for i, tn in enumerate(tnames):
        u0, v0, u1, v1 = tile_uv(tn)
        if rng.random() < 0.5:
            u0, u1 = u1, u0
        uv[i] = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
    # baked occlusion + per-card variation in 'tint' (the only self-shadowing three.js
    # gets): outer, upper cards sit at ~1.0; the crown interior and the underside of
    # each leaf clump (lobe) are darker, which gives the clumpy light-top /
    # dark-underside structure of real canopies at 50-500 m
    cen_c = corners.mean(1)
    rho = np.linalg.norm((cen_c - ctr) / rad, axis=1)
    ao = 0.86 + 0.14 * _smooth01((rho - 0.25) / 0.7)
    hf = np.clip((cen_c[:, 2] - (ctr[2] - rad[2])) / (2 * rad[2]), 0, 1)
    ao *= 0.88 + 0.12 * hf
    lob_up = np.sum(_norm(cen_c - lobe_ctr) * _Z, 1)
    ao *= (1 - LOBE_AO) + LOBE_AO * _smooth01((lob_up + 0.5) / 1.0)
    if lod == 'far':
        ao = (0.90 + 0.10 * hf) * (0.94 + 0.06 * _smooth01((rho - 0.3) / 0.6)) * P.get('far_ao', 1.0)
    var = 1 - np.abs(rng.normal(0, CARD_VAR, k))
    hue = rng.normal(0, 0.035, k)
    tint = np.ones((k, 4))
    tint[:, 0] = (1 + hue) * ao * var; tint[:, 1] = ao * var; tint[:, 2] = (1 - hue * 1.2) * ao * var
    # backlight glow (trees): the view looks into the afterglow, so the upper / outer
    # shell of a crown glows warm yellow-olive (sky light through and onto the top
    # leaves) while the lower, inner foliage stays a darker, cooler green. Smooth in
    # crown position (no per-card speckle); deterministic (no extra rng draws).
    gs = P.get('glow', 0.0)
    if gs > 0:
        d_c = (cen_c - ctr) / rad
        up_o = d_c[:, 2] / np.maximum(np.linalg.norm(d_c, axis=1), 1e-6)   # -1 underside .. +1 top shell
        g_top = _smooth01((hf - GLOW_HF[0]) / (GLOW_HF[1] - GLOW_HF[0]))
        g_out = _smooth01((rho - 0.35) / 0.55)
        g_face = _smooth01((up_o + 0.35) / 1.0)
        glow = g_top * (0.6 + 0.4 * g_out) * (0.45 + 0.55 * g_face)   # mostly height / upward shell
        rim = _smooth01((rho - 0.70) / 0.35) * _smooth01((hf - 0.15) / 0.4)   # outer side shell
        glow = np.clip(np.maximum(glow, GLOW_RIM * rim) * gs, 0, 1)
        # warm caps on the upper side of each leaf clump (hue only), strongest high in the crown
        cap = _smooth01((lob_up + 0.1) / 0.9) * (0.3 + 0.7 * g_top) * gs
        lum = 1 + (GLOW_BASE - 1) * gs + GLOW_GAIN * glow   # conifers (gs 0.5): half the shift
        warm = np.stack([1 + GLOW_WARM[c] * glow - GLOW_COOL[c] * (1 - glow) + GLOW_CAP[c] * cap for c in range(3)], 1)
        tint[:, :3] *= lum[:, None] * warm
    tint[:, :3] *= np.array(P['tone_leaf'])[None]
    # hue-preserving: lift a dark card to the TINT_FLOOR luminance and scale a card down to fit
    # <= 1, rather than clipping channels apart (a 0.6 channel clip would raise the low blue of
    # the warm tops; the old 0.45 clip darkened the crown interior)
    if gs > 0:
        lum = tint[:, :3] @ np.array([0.2126, 0.7152, 0.0722])
        tint[:, :3] *= np.maximum(TINT_FLOOR / np.maximum(lum, 1e-6), 1.0)[:, None]
        tint[:, :3] /= np.maximum(tint[:, :3].max(1), 1.0)[:, None]
    tint = np.clip(tint, 0.45 if gs > 0 else 0.6, 1.0)   # glow trees: room for the low blue of warm tops
    tint_v = np.repeat(tint, 4, 0)
    fa_v = np.repeat(fa, 4) * np.tile([0.5, 0.5, 1.0, 1.0], k)
    fp_v = np.repeat(rng.uniform(0, 2 * math.pi, k), 4)
    quads = np.arange(k * 4).reshape(k, 4)
    parts.add(V, N, uv.reshape(-1, 2), quads, 1, tint_v, _wind_bend(V[:, 2], P), np.repeat(ph, 4), fa_v, fp_v)


# ============================================================================ materials & API
_MATS: dict = {}


def materials():
    """The two shared materials (created once): {'Bark': mat, 'Foliage': mat}."""
    try:
        ok = all(_MATS.get(n) is not None and bpy.data.materials.get(_MATS[n].name) == _MATS[n] for n in ('Bark', 'Foliage'))
    except ReferenceError:   # datablocks removed (e.g. scene reset) since they were cached
        ok = False
    if not ok:
        ensure_textures()
        _MATS['Bark'] = C.pbr_material('Bark', base_color_tex=BARK, vertex_color='tint', normal_tex=BARK_N,
                                       normal_strength=1.0, roughness=0.9)
        _MATS['Foliage'] = C.pbr_material('Foliage', base_color_tex=ATLAS, vertex_color='tint', alpha_clip=True,
                                          double_sided=True, roughness=0.9)   # no lavender sky sheen on leaves
        # v3: low specular. three.js cannot occlude IBL specular with the baked vertex AO, so
        # deep canopy leaves kept a lavender sky sheen (web trees +9 blue vs Cycles).
        C.set_specular_level(_MATS['Foliage'], FOLIAGE_SPECULAR)
    return _MATS


def _lod_params(P, kind):
    if kind == 'tree':
        P.setdefault('cards_mid', 900); P.setdefault('far_lobes', 24); P.setdefault('far_cards_per', 3); P.setdefault('far_scale', 3.6)
        P.setdefault('far_min', 0.38)
        P.setdefault('mid_mass', 0.3); P.setdefault('mid_scale', 0.8)
        # integration review: at 70-220 m the ~1.5 m twig-cluster cards read as giant
        # leaves; use smaller cards, more of them, mostly canopy-mass tiles
        P['mid_scale'] = min(P['mid_scale'], 0.65)
        P['mid_mass'] = max(P['mid_mass'], 0.46)
        P['mid_mass_outer'] = True
        P['cards_mid'] = max(P['cards_mid'], 1100)
        P.setdefault('glow', 1.0)
    else:
        P.setdefault('cards_mid', 240); P.setdefault('far_lobes', 8); P.setdefault('far_cards_per', 3); P.setdefault('far_scale', 4.0)
        P.setdefault('far_min', 0.5)
        P.setdefault('far_ao', 1.05)
        P.setdefault('mid_mass', 0.25); P.setdefault('mid_scale', 0.8)


def make_tree(species: str, variant: int, lod: str = 'near', seed: int = 0):
    """Build (or reuse) the mesh datablock ``Tree|{species}|v{variant}|{lod}``
    (suffix ``|s{seed}`` when seed != 0). Returns ``bpy.types.Mesh``.

    Origin at the trunk/stem base, Z up, metres (trunks continue ~0.3 m below 0
    so they sit into sloped ground). Materials: slot 0 'Bark', slot 1 'Foliage'.
    Custom props: height (m, same for every LOD), crown_radius (m, measured),
    species, variant, lod, tris. Attributes: 'tint' FLOAT_COLOR POINT (per-card
    variation + mild interior darkening + backlight glow on trees, 0.6..1 (trees 0.45..1);
    multiply, don't overwrite) and
    the four common.WIND_ATTRS. ``variant`` wraps modulo SPECIES[..]['variants'].
    """
    if species not in SPECIES:
        raise KeyError(species)
    if lod not in LODS:
        raise ValueError(lod)
    variant = int(variant) % SPECIES[species]['variants']
    name = f'Tree|{species}|v{variant}|{lod}' + (f'|s{seed}' if seed else '')
    budget_lod = lod
    if lod == 'xfar':      # same construction as 'far' (mass cards, no fine wood), fewer cards
        lod = 'far'
    me = bpy.data.meshes.get(name)
    if me is not None:
        return me
    mats = materials()
    sk, P, sites = _skeleton(species, variant, seed)
    kind = SPECIES[species]['kind']
    _lod_params(P, kind)
    rng = np.random.default_rng(_seed(species, variant, seed, lod, 'geo'))
    ctr, rad, ctr_low = _crown_frame(P, sites)
    budget = C.LOD_BUDGET[kind][budget_lod]
    # wood first, thinned until it fits its share of the budget; cards fill the rest
    # mid trees are seen at 70-450 m: branches are barely visible, cards carry the look
    wood_cap = budget * {'near': 0.42 if kind == 'tree' else 0.30, 'mid': 0.25 if kind == 'tree' else 0.30, 'far': 0.2}[lod]
    max_lv, min_r = P['wood'][lod]
    for attempt in range(12):
        parts = _Parts()
        if max_lv >= 0:
            _add_wood(parts, sk, P, lod, np.random.default_rng(_seed(species, variant, seed, lod, 'wood')), (max_lv, min_r))
        wood_tris = 2 * sum(len(f) for f in parts.f)
        if wood_tris <= wood_cap:
            break
        min_r = max(min_r * 1.5, 0.006 if kind == 'shrub' else 0.02)
        if attempt in (5, 8) and max_lv > 0:
            max_lv -= 1; min_r = P['wood'][lod][1]
    card_budget = int((budget - wood_tris) // 2)
    _add_cards(parts, sk, P, sites, lod, rng, ctr, rad, ctr_low, card_budget)
    d = parts.cat()
    # glTF has no per-face material on one primitive: quads become two primitives (Bark, Foliage)
    loops_uv = d['uv'][d['f'].ravel()]
    me = C.mesh_from_arrays(name, d['v'], [tuple(q) for q in d['f']], uvs=loops_uv,
                            material_indices=d['mat'], materials=(mats['Bark'], mats['Foliage']), smooth=True)
    me.normals_split_custom_set_from_vertices(_norm(d['n']).tolist())
    C.set_point_attribute(me, 'tint', d['tint'].astype(np.float32), kind='FLOAT_COLOR')
    try:
        me.color_attributes.active_color_name = 'tint'
        me.color_attributes.render_color_index = me.color_attributes.active_color_index
    except Exception:
        pass
    C.set_wind(me, d['bend'], d['ph'], d['fa'], d['fp'])
    me['height'] = round(float(P['H']), 3)   # plant height, identical for every LOD
    me['species'] = species; me['variant'] = variant; me['lod'] = budget_lod
    me['crown_radius'] = float(max(rad[0], rad[1]))
    tris = C.triangle_count(me)
    if tris > budget:
        raise RuntimeError(f'{name}: {tris} tris > budget {budget}')
    me['tris'] = tris
    return me


def build_library(lods=('near', 'mid', 'far'), seed=0):
    """Every species x variant x lod. Returns {(species, variant, lod): Mesh}."""
    ensure_textures()
    out = {}
    for sp, info in SPECIES.items():
        for v in range(info['variants']):
            for lod in lods:
                out[(sp, v, lod)] = make_tree(sp, v, lod, seed)
    return out


# ============================================================================ previews
def _preview_material(name, rgb, rough=0.95):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes.get('Principled BSDF')
    b.inputs['Base Color'].default_value = (*rgb, 1); b.inputs['Roughness'].default_value = rough
    return m


def _ground(name, x0, x1, y0, y1, zf, n=80, rgb=(0.17, 0.115, 0.07)):
    xs = np.linspace(x0, x1, n); ys = np.linspace(y0, y1, n)
    X, Y = np.meshgrid(xs, ys)
    Z = zf(X, Y)
    V = np.stack([X, Y, Z], -1).reshape(-1, 3)
    ii, jj = np.meshgrid(np.arange(n - 1), np.arange(n - 1), indexing='ij')
    a = ii * n + jj
    F = np.stack([a, a + 1, a + n + 1, a + n], -1).reshape(-1, 4)
    me = C.mesh_from_arrays(name, V, [tuple(f) for f in F], materials=(_preview_material(name + '_mat', rgb),))
    return C.object_from_mesh(name, me)


def _place(col, me, x, y, z, rot, scale=1.0):
    return C.object_from_mesh(me.name, me, col, location=(x, y, z), rotation_z=rot, scale=scale)


def _save_rgb(path, arr):
    import OpenImageIO as oiio
    arr = np.ascontiguousarray(np.clip(arr, 0, 1).astype(np.float32))
    h, w, c = arr.shape
    o = oiio.ImageOutput.create(str(path)); o.open(str(path), oiio.ImageSpec(w, h, c, oiio.UINT8))
    o.write_image((arr * 255 + 0.5).astype(np.uint8)); o.close()


def _resize(img, h):
    """Nearest/box resize to height h keeping aspect (numpy only)."""
    H, W = img.shape[:2]
    w = max(1, int(round(W * h / H)))
    yi = (np.arange(h) * H / h).astype(int); xi = (np.arange(w) * W / w).astype(int)
    return img[yi][:, xi]


def _side_by_side(out, a_path, b_img, label_gap=6):
    a = C.read_image(a_path)[..., :3]
    b = _resize(b_img[..., :3], a.shape[0])
    gap = np.ones((a.shape[0], label_gap, 3))
    _save_rgb(out, np.concatenate([a, gap, b], 1))


def _clear_scene():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)


def _debug_normal_material():
    """Atlas alpha + shading normal as colour (for the normal sanity preview)."""
    m = bpy.data.materials.get('_dbg_normals') or bpy.data.materials.new('_dbg_normals')
    m.use_nodes = True
    nt = m.node_tree; nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    geo = nt.nodes.new('ShaderNodeNewGeometry')
    vm = nt.nodes.new('ShaderNodeVectorMath'); vm.operation = 'MULTIPLY_ADD'
    vm.inputs[1].default_value = (0.5, 0.5, 0.5); vm.inputs[2].default_value = (0.5, 0.5, 0.5)
    nt.links.new(geo.outputs['Normal'], vm.inputs[0])
    em = nt.nodes.new('ShaderNodeEmission'); nt.links.new(vm.outputs[0], em.inputs['Color'])
    tex = nt.nodes.new('ShaderNodeTexImage'); tex.image = C.load_image(ATLAS)
    tr = nt.nodes.new('ShaderNodeBsdfTransparent')
    mix = nt.nodes.new('ShaderNodeMixShader')
    rnd = nt.nodes.new('ShaderNodeMath'); rnd.operation = 'ROUND'
    nt.links.new(tex.outputs['Alpha'], rnd.inputs[0])
    nt.links.new(rnd.outputs[0], mix.inputs[0]); nt.links.new(tr.outputs[0], mix.inputs[1]); nt.links.new(em.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs['Surface'])
    return m


def _photo_light_world():
    """Comparison-only dusk world, balanced so a dry-dirt plane (albedo 0.17/0.115/0.07)
    renders at the photo's dirt colour (~62,44,43 sRGB) through Khronos PBR Neutral.
    The common preview world is far more magenta than the photo's effective light."""
    h, w = 256, 512
    v = (np.arange(h) + 0.5) / h
    e = np.clip((0.5 - v) * 2, -1, 1)[:, None, None]
    zen = np.array([0.42, 0.46, 0.78]); hor = np.array([0.80, 0.58, 0.66]); gnd = np.array([0.05, 0.045, 0.04])
    t = np.clip(e, 0, 1) ** 0.45
    sky = np.where(e >= 0, hor * (1 - t) + zen * t, gnd)
    sky = np.broadcast_to(sky, (h, w, 3)).astype(np.float32)
    img = bpy.data.images.get('_photo_light') or bpy.data.images.new('_photo_light', w, h, float_buffer=True)
    px = np.concatenate([sky[::-1], np.ones((h, w, 1), np.float32)], -1)
    img.pixels.foreach_set(px.ravel())
    world = bpy.data.worlds.get('Photo light') or bpy.data.worlds.new('Photo light')
    bpy.context.scene.world = world
    world.use_nodes = True
    nt = world.node_tree; nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputWorld'); bg = nt.nodes.new('ShaderNodeBackground')
    env = nt.nodes.new('ShaderNodeTexEnvironment'); env.image = img
    nt.links.new(env.outputs['Color'], bg.inputs['Color']); nt.links.new(bg.outputs['Background'], out.inputs['Surface'])


def _scene_light_world() -> bool:
    """Comparison world that matches the FINAL scene lighting: the sky module's
    textures/sky_equirect.png times build_scene.LIGHT_GAIN / LIGHT_STRENGTH (read
    from the source, nothing imported or modified). Falls back to
    _photo_light_world() and returns False when the sky texture is missing."""
    import re
    p = C.tex_path('sky_equirect.png')
    if not p.exists():
        _photo_light_world()
        return False
    gain, strength = (0.80, 1.0, 0.86), 1.0
    try:
        txt = (C.SRC_DIR / 'build_scene.py').read_text()
        m = re.search(r'^LIGHT_GAIN\s*=\s*\(([^)]*)\)', txt, re.M)
        if m:
            gain = tuple(float(x) for x in m.group(1).split(',')[:3])
        m = re.search(r'^LIGHT_STRENGTH\s*=\s*([0-9.]+)', txt, re.M)
        if m:
            strength = float(m.group(1))
    except (OSError, ValueError):
        pass
    world = bpy.data.worlds.get('Scene light (comparison)') or bpy.data.worlds.new('Scene light (comparison)')
    bpy.context.scene.world = world
    world.use_nodes = True
    nt = world.node_tree; nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputWorld'); bg = nt.nodes.new('ShaderNodeBackground')
    bg.inputs['Strength'].default_value = strength
    env = nt.nodes.new('ShaderNodeTexEnvironment'); env.image = C.load_image('sky_equirect.png', 'sRGB')
    mix = nt.nodes.new('ShaderNodeMix'); mix.data_type = 'RGBA'; mix.blend_type = 'MULTIPLY'
    mix.inputs['Factor'].default_value = 1.0
    mix.inputs[7].default_value = (*gain, 1.0)
    nt.links.new(env.outputs['Color'], mix.inputs[6])
    nt.links.new(mix.outputs[2], bg.inputs['Color']); nt.links.new(bg.outputs['Background'], out.inputs['Surface'])
    return True


def _ref_crop(ref, x0, y0, x1, y1):
    if not ref or not Path(ref).exists():
        return None
    return C.read_image(ref)[y0:y1, x0:x1, :3]


def run_previews(outdir: str, which: str = 'abcdefghi', ref: str | None = None) -> list[str]:
    """Render the preview set into ``outdir`` (resets the scene). ``ref``: optional
    path to the reference photo for the side-by-side comparisons of (b) and (c).

    a lineups (near), b mid cluster 60-150 m, c far clumps 500-800 m, d close-ups,
    e alpha / normal sanity, f LOD compare, g LOD sheet + report, h bark close-up,
    i mid|far LOD switch at 170-300 m. a, d-h use common.setup_preview_world();
    b, c and i are also rendered under the final scene light (_scene_light_world)."""
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    C.reset_scene()
    ensure_textures(force=True)
    C.setup_preview_world()
    lib = build_library()
    done = []
    sc = bpy.context.scene
    rng = np.random.default_rng(7)

    def R(name, **kw):
        p = outdir / f'{name}.png'
        t = time.time()
        C.render_preview(p, **kw)
        print(f'[trees] rendered {p.name} in {time.time() - t:.1f}s')
        done.append(str(p))
        return p

    if 'a' in which:
        # (a1) broadleaf trees on an arc ~30 m away
        _clear_scene(); col = C.collection('preview')
        _ground('dirt', -1500, 1500, -100, 3000, lambda x, y: 0 * x, n=2)
        row = [('coast_live_oak', 0), ('coast_live_oak', 1), ('coast_live_oak', 2), ('street_tree', 0), ('street_tree', 1)]
        for i, (sp, v) in enumerate(row):
            a = math.radians(-40 + 20 * i)
            _place(col, lib[(sp, v, 'near')], 31 * math.sin(a), 31 * math.cos(a), 0, rng.uniform(0, 6.28))
        R('a1_lineup_broadleaf', camera_location=(0, 0, 1.6), target=(0, 30, 5.0), lens=19)
        # (a2) conifers
        _clear_scene(); col = C.collection('preview')
        _ground('dirt', -1500, 1500, -100, 3000, lambda x, y: 0 * x, n=2)
        row = [('monterey_pine', 0), ('italian_cypress', 0), ('italian_cypress', 1), ('monterey_pine', 1)]
        for i, (sp, v) in enumerate(row):
            a = math.radians(-27 + 18 * i)
            _place(col, lib[(sp, v, 'near')], 34 * math.sin(a), 34 * math.cos(a), 0, rng.uniform(0, 6.28))
        R('a2_lineup_conifers', camera_location=(0, 0, 1.6), target=(0, 34, 9.0), lens=19)
        # (a3) shrubs ~9 m away
        _clear_scene(); col = C.collection('preview')
        _ground('dirt', -1500, 1500, -100, 3000, lambda x, y: 0 * x, n=2)
        row = [('chaparral_shrub', 0), ('chaparral_shrub', 1), ('chaparral_shrub', 2), ('yard_shrub', 0), ('yard_shrub', 1),
               ('scrub_sapling', 0), ('scrub_sapling', 1)]
        for i, (sp, v) in enumerate(row):
            a = math.radians(-33 + 11 * i)
            _place(col, lib[(sp, v, 'near')], 9 * math.sin(a), 9 * math.cos(a), 0, rng.uniform(0, 6.28))
        R('a3_lineup_shrubs', camera_location=(0, 0, 1.6), target=(0, 9, 0.9), lens=24)
    if 'b' in which:
        _clear_scene(); col = C.collection('preview')
        slope = lambda x, y: np.maximum(y - 40, 0) * 0.16 + 1.2 * np.sin(x / 13.0)
        _ground('hill', -120, 120, 20, 260, slope, n=120, rgb=(0.24, 0.16, 0.075))
        mix = [('coast_live_oak', 0), ('coast_live_oak', 1), ('coast_live_oak', 2), ('coast_live_oak', 0), ('coast_live_oak', 2),
               ('street_tree', 0), ('street_tree', 1), ('monterey_pine', 0), ('italian_cypress', 0), ('yard_shrub', 0)]
        for i in range(70):
            y = rng.uniform(60, 150); x = rng.uniform(-30, 30) * (y / 100)
            sp, v = mix[rng.integers(len(mix))]
            z = float(slope(np.array(x), np.array(y)))
            _place(col, lib[(sp, v, 'mid')], x, y, z - 0.2, rng.uniform(0, 6.28), rng.uniform(0.85, 1.15))
        cam = dict(camera_location=(0, 0, 19.0), target=(0, 100, 15), lens=70)
        R('b_mid_cluster', **cam)
        # the same view under the final scene's light (sky_equirect x LIGHT_GAIN), with
        # and without tree self-shadowing (three.js has no sky occlusion: only 'tint')
        _scene_light_world()
        R('b3_mid_cluster_scene_light', **cam)
        trees_objs = [o for o in col.objects if o.name.startswith('Tree|')]
        for o in trees_objs:
            o.visible_shadow = False
        R('b4_mid_cluster_scene_light_noshadow', **cam)
        for o in trees_objs:
            o.visible_shadow = True
        C.setup_preview_world()
        crop = _ref_crop(ref, 0, 600, 360, 780)
        if crop is not None:
            _side_by_side(outdir / 'b_mid_cluster_vs_ref.png', outdir / 'b3_mid_cluster_scene_light.png', crop)
            _side_by_side(outdir / 'b_mid_cluster_noshadow_vs_ref.png', outdir / 'b4_mid_cluster_scene_light_noshadow.png', crop)
            done += [str(outdir / 'b_mid_cluster_vs_ref.png'), str(outdir / 'b_mid_cluster_noshadow_vs_ref.png')]
    if 'c' in which:
        _clear_scene(); col = C.collection('preview')
        slope = lambda x, y: np.maximum(y - 350, 0) * 0.28 + 9 * np.sin(x / 70.0) * np.clip((y - 350) / 200, 0, 1)
        _ground('hill', -500, 500, 100, 1200, slope, n=160, rgb=(0.26, 0.17, 0.075))
        far = [('coast_live_oak', 0), ('coast_live_oak', 1), ('coast_live_oak', 2), ('street_tree', 0), ('monterey_pine', 0), ('chaparral_shrub', 1)]
        for g in range(14):
            gx = rng.uniform(-170, 170); gy = rng.uniform(500, 800); nn = rng.integers(4, 22)
            for i in range(nn):
                x = gx + rng.normal(0, 14); y = gy + rng.normal(0, 10)
                sp, v = far[rng.integers(len(far))] if rng.random() < 0.35 else ('coast_live_oak', int(rng.integers(3)))
                z = float(slope(np.array(x), np.array(y)))
                _place(col, lib[(sp, v, 'far')], x, y, z - 0.3, rng.uniform(0, 6.28), rng.uniform(0.8, 1.2))
        R('c_far_clumps', camera_location=(0, 0, 1.6), target=(0, 650, 95), lens=120)
        _scene_light_world()
        R('c2_far_clumps_scene_light', camera_location=(0, 0, 1.6), target=(0, 650, 95), lens=120)
        C.setup_preview_world()
        crop = _ref_crop(ref, 760, 600, 1086, 760)
        if crop is not None:
            _side_by_side(outdir / 'c_far_clumps_vs_ref.png', outdir / 'c2_far_clumps_scene_light.png', crop)
            done.append(str(outdir / 'c_far_clumps_vs_ref.png'))
    if 'i' in which:
        # LOD switch check where far actually switches in (placement.py: mid < 160 m < far):
        # the same hillside grove at 170-300 m, mid LOD on the left half, far LOD on the right
        _clear_scene(); col = C.collection('preview')
        slope = lambda x, y: np.maximum(y - 120, 0) * 0.22
        _ground('hill', -400, 400, 0, 700, slope, n=120, rgb=(0.26, 0.17, 0.075))
        sp_mix = [('coast_live_oak', 0), ('coast_live_oak', 1), ('coast_live_oak', 2), ('street_tree', 0),
                  ('street_tree', 1), ('monterey_pine', 0), ('monterey_pine', 1), ('italian_cypress', 1)]
        r2 = np.random.default_rng(11)
        for i in range(90):
            y = r2.uniform(170, 300); x = r2.uniform(-1, 1) * y * 0.16
            sp, v = sp_mix[r2.integers(len(sp_mix))]
            z = float(slope(np.array(x), np.array(y)))
            _place(col, lib[(sp, v, 'mid' if x < 0 else 'far')], x, y, z - 0.3, r2.uniform(0, 6.28), r2.uniform(0.85, 1.15))
        _scene_light_world()
        R('i_lod_switch_mid_left_far_right', camera_location=(0, 0, 1.6), target=(0, 230, 22), lens=55)
        C.setup_preview_world()
    if 'd' in which:
        _clear_scene(); col = C.collection('preview')
        _ground('dirt', -1500, 1500, -100, 3000, lambda x, y: 0 * x, n=2)
        _place(col, lib[('coast_live_oak', 0, 'near')], 0, 8.5, 0, 0.6)
        R('d1_closeup_oak', camera_location=(1.5, 0, 1.6), target=(0, 8.5, 3.6), lens=18)
        _clear_scene(); col = C.collection('preview')
        _ground('dirt', -1500, 1500, -100, 3000, lambda x, y: 0 * x, n=2)
        _place(col, lib[('scrub_sapling', 0, 'near')], -0.6, 3.5, 0, 0.3)
        _place(col, lib[('scrub_sapling', 1, 'near')], 1.1, 5.0, 0, 1.3)
        _place(col, lib[('chaparral_shrub', 0, 'near')], 3.6, 7.0, 0, 2.0)
        R('d2_closeup_sapling', camera_location=(0, 0, 1.3), target=(0.6, 4.0, 0.6), lens=30)
    if 'e' in which:
        _clear_scene(); col = C.collection('preview')
        _ground('dirt', -1500, 1500, -100, 3000, lambda x, y: 0 * x, n=2)
        me = lib[('coast_live_oak', 0, 'near')]
        _place(col, me, 0, 22, 0, 0.6)
        p1 = R('e1_oak_shaded', camera_location=(0, 0, 1.6), target=(0, 22, 4.5), lens=35, samples=48)
        old = me.materials[1]; me.materials[1] = _debug_normal_material()
        p2 = R('e2_oak_normals', camera_location=(0, 0, 1.6), target=(0, 22, 4.5), lens=35, samples=16)
        me.materials[1] = old
        _clear_scene(); col = C.collection('preview')
        _place(col, me, 0, 0, 0, 0.6)
        ctr = me['crown_radius']
        p3 = R('e3_card_edges', camera_location=(0.0, -ctr - 2.6, 5.0), target=(0, 0, 5.2), lens=50, samples=48)
        a = [C.read_image(p)[..., :3] for p in (p1, p2)]
        _save_rgb(outdir / 'e_alpha_normal_sanity.png', np.concatenate([a[0], np.ones((a[0].shape[0], 6, 3)), a[1]], 1))
        done.append(str(outdir / 'e_alpha_normal_sanity.png'))
    if 'f' in which:
        _clear_scene(); col = C.collection('preview')
        _ground('dirt', -1500, 1500, -100, 3000, lambda x, y: 0 * x, n=2)
        for i, lod in enumerate(LODS):
            _place(col, lib[('coast_live_oak', 0, lod)], (i - 1) * 16, 80, 0, 0.6)
        R('f_lod_compare_oak', camera_location=(0, 0, 1.6), target=(0, 80, 5), lens=45)
        _clear_scene(); col = C.collection('preview')
        _ground('dirt', -1500, 1500, -100, 3000, lambda x, y: 0 * x, n=2)
        for i, lod in enumerate(LODS):
            _place(col, lib[('monterey_pine', 0, lod)], (i - 1) * 12, 70, 0, 0.6)
            _place(col, lib[('chaparral_shrub', 1, lod)], (i - 1) * 12 + 4, 64, 0, 0.6)
        R('f_lod_compare_pine_shrub', camera_location=(0, 0, 1.6), target=(0, 70, 7), lens=45)
    if 'g' in which:
        # LOD consistency sheet: every species/variant as near | mid | far, transparent film,
        # with silhouette size and mean colour measured per LOD
        rows, report = [], []
        for sp, info in SPECIES.items():
            for v in range(info['variants']):
                _clear_scene(); col = C.collection('preview')
                ms = [lib[(sp, v, lod)] for lod in LODS]
                H = ms[0]['height']; cr = ms[0]['crown_radius']
                d = 2.4 * max(cr * 1.3, H * 0.45)
                for i, me in enumerate(ms):
                    _place(col, me, (i - 1) * d, 0, 0, 0.0)
                D = 3 * d * 1.15 / 0.72
                p = outdir / f'_g_{sp}_v{v}.png'
                C.render_preview(p, camera_location=(0, -D, H * 0.5), target=(0, 0, H * 0.5), lens=50,
                                 resolution=(720, 240), samples=24, film_transparent=True)
                img = C.read_image(p)
                # split the strip half-way between the plants (not in equal thirds), so a
                # wide near crown cannot leak into the mid panel and inflate its width
                ppm = img.shape[1] / (2 * D * 18.0 / 50)
                cut = [0, int(round(img.shape[1] / 2 - d * ppm / 2)), int(round(img.shape[1] / 2 + d * ppm / 2)), img.shape[1]]
                stats = []
                for i in range(3):
                    part = img[:, cut[i]:cut[i + 1]]
                    a = part[..., 3] > 0.5
                    ys, xs = np.nonzero(a)
                    if len(xs) == 0:
                        stats.append((0, 0, (0, 0, 0))); continue
                    stats.append((xs.max() - xs.min() + 1, ys.max() - ys.min() + 1, tuple(np.round(part[..., :3][a].mean(0) * 255, 1))))
                report.append(f'{sp:16s} v{v} ' + '  '.join(f'{lod}: {w}x{h}px rgb{c}' for lod, (w, h, c) in zip(LODS, stats)))
                bg = np.array([0.80, 0.62, 0.72])
                rows.append(img[..., :3] * img[..., 3:4] + bg * (1 - img[..., 3:4]))
                Path(p).unlink()
        sheet = np.concatenate([np.concatenate(rows[i:i + 2], 1) if i + 1 < len(rows) else np.concatenate([rows[i], np.ones_like(rows[i])], 1)
                                for i in range(0, len(rows), 2)], 0)
        _save_rgb(outdir / 'g_lod_sheet.png', sheet)
        (outdir / 'g_lod_report.txt').write_text('\n'.join(report) + '\n')
        print('[trees] LOD report\n' + '\n'.join(report))
        done.append(str(outdir / 'g_lod_sheet.png'))
    if 'h' in which:
        _clear_scene(); col = C.collection('preview')
        _ground('dirt', -1500, 1500, -100, 3000, lambda x, y: 0 * x, n=2)
        _place(col, lib[('coast_live_oak', 0, 'near')], 0, 2.6, 0, 0.6)
        C.setup_preview_world(strength=3.0)
        R('h_bark_closeup', camera_location=(0.3, 0, 1.2), target=(0, 2.6, 1.3), lens=35, samples=48)
        C.setup_preview_world()
    return done


if __name__ == '__main__':
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    if '--preview' in argv:
        out = argv[argv.index('--preview') + 1]
        which = argv[argv.index('--only') + 1] if '--only' in argv else 'abcdefghi'
        ref = argv[argv.index('--ref') + 1] if '--ref' in argv else None
        t0 = time.time()
        files = run_previews(out, which, ref)
        print('[trees] previews:', *files, sep='\n  ')
        print(f'[trees] total {time.time() - t0:.1f}s')
    else:
        C.reset_scene()
        t0 = time.time()
        lib = build_library()
        for k, me in lib.items():
            print(f'{me.name:42s} {C.triangle_count(me):6d} tris  h={me["height"]:.2f}')
        print(f'[trees] built {len(lib)} meshes in {time.time() - t0:.1f}s')
