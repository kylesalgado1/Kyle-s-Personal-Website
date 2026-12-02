"""Terrain height field and site layout for the sunset neighbourhood.

Layout (metres, camera at origin looking +Y, eye 1.62 m above the lot):
  * y  -40 .. 13   vacant lot of dry dirt and weeds where the viewer stands
  * y   13 .. 32   the lot slopes 2 m down to the road (the photo looks across
                   rooftops from a raised lot)
  * y   33 .. 43   two-lane asphalt road running left-right (gently curving)
  * y   43 .. 160  dry grass field dipping into a shallow swale
  * y  160 .. 1100 neighbourhood on contour-following streets at the foot of the hills
  * y 1100 .. 1900 v4: the subdivision climbs the foothills (FOOT_A) on hillside streets, oak
                   woodland in the ravines and in a belt above it (placement.hood_edge_y / lw_top)
  * y 1700 .. 2600 the open hill faces, steep near the crest (RISE_T0, RISE_POW), scrub
                   in the gullies, a lower spur on the left (left_spur); the crest is
                   fitted to the photo's skyline (skyline_fit): summit ~6.2 deg above the
                   horizon, 2.4-2.6 km away
  * beyond         a fainter second range for depth

Everything beyond the field is laid out in "scaled" coordinates (divide by S):
S stretches distances so angles match the photo without growing any asset.

All functions are numpy-vectorised: pass arrays of x and y.
"""
from __future__ import annotations

import math

import numpy as np

ROAD_HALF_WIDTH = 4.6          # two lanes + gutters
ROAD_Y = 38.0                  # centre line at x = 0
ROAD_Z = -2.0                  # road sits 2 m below the viewer's lot
HOOD_RISE = 48.0               # metres the neighbourhood climbs before the open hills
S = 1.6                        # horizontal stretch of the far landscape (photo depth)
# Hill rise profile: height = ridge_height * ((t - RISE_T0) / (1 - RISE_T0)) ** RISE_POW, t = y / ridge_y.
RISE_T0 = 0.45
RISE_POW = 2.6
# v4 foothills: in the photo the subdivision climbs the lower third of the hill (roofs up to ~4 deg
# above the horizon on the left, ~3.3 deg on the right). FOOT_A lifts the lower slopes (t in FOOT_T)
# by FOOT_A * (1 - up) ** 1.5 of the ridge height, which is exactly 0 at the crest (t = 1), so the
# fitted skyline does not move.
FOOT_A = 0.26
FOOT_T = (0.40, 0.80)
FOLD_GAIN = 2.6   # v4: ravine depth on the open upper face (x v3)


def foot_weight(x):
    """Foothill strength across the view (real x): full on the left and centre, where the photo's
    houses climb highest, easing off on the right shoulder."""
    xs = np.asarray(x, dtype=np.float64) / S
    return 1.0 - 0.45 * smoothstep(-100, 700, xs) + 0.15 * smoothstep(-200, -700, xs)


def road_center_y(x):
    x = np.asarray(x, dtype=np.float64)
    return ROAD_Y + 3.0 * np.sin(x / 140.0) + 0.9 * np.sin(x / 47.0 + 1.3) + 0.02 * x


# ------------------------------------------------------------ value noise (2-D)
def _hash2(ix, iy, seed):
    h = (ix * 374761393 + iy * 668265263 + seed * 2147483647) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((h ^ (h >> 16)) & 0xFFFFFF) / float(0xFFFFFF)


def value_noise(x, y, seed=0):
    x = np.asarray(x, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    ix = np.floor(x).astype(np.int64); iy = np.floor(y).astype(np.int64)
    fx = x - ix; fy = y - iy
    sx = fx * fx * (3 - 2 * fx); sy = fy * fy * (3 - 2 * fy)
    a = _hash2(ix, iy, seed); b = _hash2(ix + 1, iy, seed)
    c = _hash2(ix, iy + 1, seed); d = _hash2(ix + 1, iy + 1, seed)
    return (a + (b - a) * sx) + ((c + (d - c) * sx) - (a + (b - a) * sx)) * sy


def fbm(x, y, octaves=5, seed=0, lacunarity=2.03, gain=0.5):
    total = np.zeros(np.broadcast(np.asarray(x), np.asarray(y)).shape)
    amp, norm = 1.0, 0.0
    fx, fy = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    for o in range(octaves):
        total = total + amp * (value_noise(fx, fy, seed + 17 * o) * 2 - 1)
        norm += amp
        amp *= gain
        # rotate each octave to hide grid alignment
        fx, fy = (fx * 0.8 - fy * 0.6) * lacunarity, (fx * 0.6 + fy * 0.8) * lacunarity
    return total / norm


def ridged(x, y, octaves=5, seed=0):
    total = np.zeros(np.broadcast(np.asarray(x), np.asarray(y)).shape)
    amp, norm = 1.0, 0.0
    fx, fy = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    for o in range(octaves):
        n = 1 - np.abs(value_noise(fx, fy, seed + 31 * o) * 2 - 1)
        total = total + amp * n * n
        norm += amp
        amp *= 0.5
        fx, fy = (fx * 0.8 - fy * 0.6) * 2.1, (fx * 0.6 + fy * 0.8) * 2.1
    return total / norm


def gully(x, y):
    """Downslope gullies: noise stretched along y (toward the viewer), in -1..1."""
    x = np.asarray(x, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    warp = 60.0 * fbm(x / 400.0, y / 400.0, 2, seed=8)
    return fbm((x + warp) / 95.0, y / 700.0, 4, seed=6) * 1.6


def smoothstep(e0, e1, x):
    t = np.clip((np.asarray(x, dtype=np.float64) - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


# ------------------------------------------------------------------- hills
def ridge_distance_y(x):
    """Distance (y, real metres) of the main ridge crest as a function of x."""
    xs = np.asarray(x, dtype=np.float64) / S
    return S * (1450 + 240 * np.sin(xs / 900.0 + 0.4) + 110 * np.sin(xs / 340.0 + 2.0))


# Crest correction (metres, real x) measured against the photo's skyline through the
# photo-match camera (v3): the summit stays at x ~ -300, the left flank dips into a saddle
# at x ~ -450 before the far-left rise, and the right shoulder falls faster. Between
# x -218 and 272 the photo is hidden by the person; values there are interpolated.
_SKY_X = np.array([-1600, -900, -530, -490, -450, -410, -370, -335, -297, -258, -218, 0, 272, 310, 350,
                   390, 430, 470, 700, 1600], float)
_SKY_DH = np.array([-20, -24, -24, -41, -46, -40, -28, -18, -14, -20, -32, -30, -34, -24, -21,
                    -43, -44, -51, -52, -45], float)
_SKY_GRID = np.arange(-4000.0, 4000.1, 5.0)


def _skyline_table():
    v = np.interp(_SKY_GRID, _SKY_X, _SKY_DH)
    k = np.exp(-0.5 * (np.arange(-24, 25) * 5.0 / 20.0) ** 2); k /= k.sum()   # sigma 20 m
    return np.convolve(np.pad(v, 24, mode='edge'), k, mode='valid')


_SKY_TABLE = _skyline_table()


def skyline_fit(x_real):
    return np.interp(np.asarray(x_real, dtype=np.float64), _SKY_GRID, _SKY_TABLE)


def ridge_height(x):
    """Crest height of the main ridge, shaped after the photo's skyline: a rounded
    summit a little left of the view centre, a saddle, and a long shoulder that
    falls to about half the summit angle on the right (takes real x)."""
    x = np.asarray(x, dtype=np.float64) / S
    peak = 80 * np.exp(-((x + 190) / 420) ** 2)
    saddle = -15 * np.exp(-((x - 70) / 160) ** 2)
    right_descent = -45 * smoothstep(0, 900, x) - 35 * smoothstep(900, 2000, x)
    far_left = 40 * smoothstep(-500, -1300, x) + 18 * np.exp(-((x + 1100) / 260) ** 2)
    undulate = 9 * np.sin(x / 260.0 + 0.7) + 4 * np.sin(x / 123.0 + 2.1)
    return 182 + peak + saddle + right_descent + far_left + undulate + skyline_fit(x * S)


def height(x, y):
    """Ground elevation z (metres) at world (x, y)."""
    x = np.asarray(x, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    r = np.hypot(x, y)
    xs, ys = x / S, y / S                       # far landscape is authored in scaled units

    # --- the main hill mass: profile rising from the valley to the crest
    ry = ridge_distance_y(x)
    rh = ridge_height(x)
    t = np.clip(y / ry, -0.5, 3.0)
    # power-law rise (stays steepening, so the true crest is the skyline seen from
    # the valley), rounded into the crest with a smooth minimum
    up = np.clip((t - RISE_T0) / (1 - RISE_T0), 0, 1.3) ** RISE_POW
    up = up + FOOT_A * foot_weight(x) * smoothstep(FOOT_T[0], FOOT_T[1], t) * np.clip(1.0 - up, 0, 1) ** 1.5
    k = 0.08
    crest = 1.0 - k * np.log(2.0)
    up_round = -k * np.log(np.exp(-up / k) + np.exp(-1.0 / k))
    rise = np.where(t <= 1.0, rh * up_round, rh * crest * np.exp(-((t - 1.0) / 0.55) ** 2))
    # ravines and spurs that run down the slope (kept soft: East Bay hills are
    # smooth, rounded grassland, not craggy)
    face = hill_face(x, y)
    spurs = (ridged(xs / 300.0, ys / 520.0, 4, seed=3) - 0.45) * 40 * face
    ravines = gully(xs, ys) * 22 * face
    folds = (spurs + ravines) * smoothstep(1.25, 0.6, t) * np.clip(rise / 60.0, 0, 1)
    # v4: the open upper face (t 0.78..0.97, 4-6 deg above the horizon) gets deeper ravines, like
    # the photo's dark ravine from the summit between pale spurs. Only the hollows are carved
    # (min(folds, 0)), so nothing rises and the fitted skyline (the crest at t = 1) stays put; the
    # foothills under the houses keep v3's gentle folds.
    carve = (FOLD_GAIN - 1.0) * smoothstep(0.70, 0.80, t) * smoothstep(0.99, 0.94, t)
    hills = rise + folds + carve * np.minimum(folds, 0.0)
    hills = hills + left_spur(x, y)

    # --- second, farther range peeking over the saddle
    back = (110 + 70 * fbm(xs / 1400.0, 3.0, 3, seed=9)) * np.exp(-((ys - 2950) / 700) ** 2)
    back += 60 * fbm(xs / 600.0, ys / 600.0, 4, seed=11) * smoothstep(2300, 2900, ys)

    # --- neighbourhood: houses climb the foot of the hills in tiers (0 -> HOOD_RISE m);
    # the town sits lower on the right so the grass shoulder stays above its roofs
    hood = HOOD_RISE * smoothstep(55, 700, ys) * (1 + 0.15 * np.sin(xs / 260.0 + 0.4)) \
        * (1 - 0.75 * smoothstep(0, 600, xs)) \
        + 6 * fbm(xs / 140.0, ys / 140.0, 3, seed=13) * smoothstep(60, 180, y)
    toe = 1 - 0.4 * smoothstep(50, 500, xs) * smoothstep(300, 700, ys) * smoothstep(1250, 1000, ys)

    # --- near field: the viewer's lot, its bank down to the road, the bank beyond the road
    lot_edge = road_center_y(x) - ROAD_HALF_WIDTH - 1.5
    terrace = ROAD_Z * smoothstep(13.0, lot_edge, y)
    swale = near_field(x, y)
    local = 0.35 * fbm(x / 9.0, y / 9.0, 4, seed=21) + 0.12 * fbm(x / 2.3, y / 2.3, 3, seed=23)

    z = (np.maximum(hills, 0) + back + hood) * toe + terrace + swale
    z = z + local * smoothstep(80, 10, r)

    # --- carve the road bed and its shoulders flat
    rc = road_center_y(x)
    d = np.abs(y - rc)
    road_mask = smoothstep(ROAD_HALF_WIDTH + 7.0, ROAD_HALF_WIDTH + 0.4, d)
    road_z = ROAD_Z + 0.06 * (1 - (d / ROAD_HALF_WIDTH) ** 2).clip(0, 1)  # crown
    z = z * (1 - road_mask) + road_z * road_mask
    # behind the camera the land falls away gently (only seen when orbiting)
    z = z + np.where(y < -40, -0.04 * (-40 - y), 0)
    return z


def swale_v4(y):
    """v4's field swale (kept as is from y ~250 m on, so the rows behind the first are unchanged)."""
    return -5.0 * smoothstep(55, 150, y) * (1 - smoothstep(230, 420, y))


# v5 near field beyond the road, measured on the photo (match view, horizon row 760, 2611 px/rad):
#   right of the centre a dry-grass bank rises from the far curb to a ragged crest (straw tops at
#   rows ~860-870); only the tops of the first row's grey back fences (rows ~837-860) and the roofs
#   of one-storey houses (rows ~765-815) show over it: their lots sit on a terrace ~1.75 m below
#   the road, hidden behind the crest.
#   left of the centre there is no bank: the strip beyond the curb is narrow and the ground falls
#   away behind it to the first row (the photo's two-storey tile-roofed house, ridge row ~787).
# The change happens across the view centre, which the photo does not show. Two windows: the bank
# (crest) appears only inside the photo's unseen centre..right, while the first row's ground level
# (which street 0 follows) changes over a wide window, so the street's grade stays gentle.
BANK_TOE = 7.0          # metres beyond the road centre line where the bank starts (past the apron)
BANK_CREST = 18.5       # right: crest (mean), metres beyond the road centre line
BANK_H = 1.0            # right: crest height above the road (the left has no bank)
HOLLOW = (-6.2, -1.75)  # ground beyond the crest relative to the road: left, right (terrace)
HOLLOW_RUN = (72.0, 34.0)  # how far beyond the crest it takes to get there: left, right
SIDE_AZ = (-0.23, 0.17)    # azimuth (rad) window of the left -> right change of the ground level
SIDE_E = 0.15              # eased ends of that ramp (fraction of the window): a near-constant grade
BANK_AZ = (-0.08, 0.10)    # azimuth window in which the bank and its crest appear
# left of the bank a low, ragged lip of spoil runs along the far curb: its short straw is the photo's
# narrow strip, whose top just meets the tile-roofed house's base. Toward the centre it grows (to
# LIP_H + LIP_RISE) so street 0, which climbs to the right terrace there, stays hidden behind it,
# and hands over to the bank.
LIP_H, LIP_RISE = 0.45, 0.5
LIP_GROW, LIP_AZ = (-0.17, -0.09), (-0.03, 0.07)
# From the tile-roofed house to the bank (the photo's unseen centre) the lip's straw alone hid street
# 0 and its sidewalk, and grey scraps showed through its gaps: there the lip's own top hides them (on
# the terrain mesh, whose rings are ~3 m apart here: the extra rise keeps a top LIP_HIDE_TOP metres
# deep, so a ring always lands on it). In front of the tile-roofed house its top meets the house's
# base, as the photo's strip does. Trapezoid window in azimuth (rad).
LIP_HIDE = 0.30
LIP_HIDE_AZ = (-0.43, -0.40, -0.070, 0.0)
# In front of the left houses (az < LIP_HIDE_AZ_TILE) a lower rise is enough to hide street 0's far
# sidewalk, which the web's thinner straw tips otherwise let through as a pale line under the houses.
LIP_HIDE_LEFT, LIP_HIDE_AZ_TILE = 0.75, (-0.235, -0.205)
# At the tile-roofed house's foot (turned corner-on, its right side recedes) a sliver of the far
# sidewalk still showed between the lip's top and the house's base: a little more rise there
LIP_HIDE_TILE, LIP_HIDE_TILE_AZ = 0.4, (-0.215, -0.200, -0.125, -0.110)
LIP_HIDE_TOP = (2.5, 8.0)     # metres beyond BANK_TOE: the extra rise's full-height part


def ease_ramp(a0, a1, v, e):
    """0 -> 1 from a0 to a1: linear in the middle, quadratic ease over the first and last e of the
    window (peak slope 1 / (1 - e) of the mean, vs 1.5 for a smoothstep)."""
    t = np.clip((np.asarray(v, dtype=np.float64) - a0) / (a1 - a0), 0.0, 1.0)
    k = 1.0 / (2.0 * e * (1.0 - e))
    return np.where(t < e, k * t * t, np.where(t > 1.0 - e, 1.0 - k * (1.0 - t) ** 2, (t - 0.5 * e) / (1.0 - e)))


def bank_frame(x, y):
    """(s, sc, wb): distance beyond the road centre line, the bank crest's distance, and the bank
    weight (0 left .. 1 right) at (x, y)."""
    x = np.asarray(x, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    s = y - road_center_y(x)
    wb = smoothstep(BANK_AZ[0], BANK_AZ[1], np.arctan2(x, np.maximum(y, 1.0)))   # the bank
    # ragged crest: its distance and height wander along the road; on the left it is the apron edge
    sc = BANK_TOE + (BANK_CREST - BANK_TOE + 2.5 * fbm(x / 26.0, 3.7, 3, seed=141)) * wb
    return s, sc, wb


def lip_hide_weight(az):
    """0..1: where the lip's extra rise (LIP_HIDE) stands, by azimuth."""
    a0, a1, a2, a3 = LIP_HIDE_AZ
    left = LIP_HIDE_LEFT + (1.0 - LIP_HIDE_LEFT) * smoothstep(LIP_HIDE_AZ_TILE[0], LIP_HIDE_AZ_TILE[1], az)
    t0, t1, t2, t3 = LIP_HIDE_TILE_AZ
    tile = 1.0 + LIP_HIDE_TILE * smoothstep(t0, t1, az) * (1.0 - smoothstep(t2, t3, az))
    return smoothstep(a0, a1, az) * left * tile * (1.0 - smoothstep(a2, a3, az))


def lip_hide_profile(s):
    """0..1 across the lip (s: metres beyond the road centre line) of its extra rise."""
    t0, t1 = LIP_HIDE_TOP
    return smoothstep(BANK_TOE + 0.5, BANK_TOE + t0, s) * (1.0 - smoothstep(BANK_TOE + t1, BANK_TOE + t1 + 8.0, s))


def near_field_lift(x, y):
    """How much v5's near field raised the ground over v4's swale (metres; beyond the road)."""
    return near_field(x, y) - swale_v4(np.asarray(y, dtype=np.float64))


def near_field(x, y):
    """Bank, crest and the first row's ground beyond the road, relative to the road level (v5).
    Equals v4's swale from y = 250 m (or r = 400 m) on, blending from 180 m (300 m)."""
    x = np.asarray(x, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    az = np.arctan2(x, np.maximum(y, 1.0))
    wr = ease_ramp(SIDE_AZ[0], SIDE_AZ[1], az, SIDE_E)  # ground level (and the street on it)
    s, sc, wb = bank_frame(x, y)
    hc = BANK_H * wb * (1.0 + 0.45 * fbm(x / 15.0, 8.3, 3, seed=143))
    bank = hc * smoothstep(BANK_TOE, np.maximum(sc, BANK_TOE + 1.0), s)
    run = HOLLOW_RUN[0] + (HOLLOW_RUN[1] - HOLLOW_RUN[0]) * wr
    depth = HOLLOW[0] * (1.0 - wr) + HOLLOW[1] * wr
    fall = smoothstep(sc + wb, sc + run, s)
    near = bank * (1.0 - fall) + depth * fall
    lip = (LIP_H + LIP_RISE * smoothstep(LIP_GROW[0], LIP_GROW[1], az)) \
        * (0.7 + 0.6 * smoothstep(-0.35, 0.35, fbm(x / 16.0, 5.1, 3, seed=147))) \
        * (1.0 - smoothstep(LIP_AZ[0], LIP_AZ[1], az))
    near = near + lip * smoothstep(BANK_TOE, BANK_TOE + 3.0, s) * (1.0 - smoothstep(BANK_TOE + 5.0, BANK_TOE + 14.0, s))
    hide = LIP_HIDE * lip_hide_weight(az) * (0.9 + 0.2 * smoothstep(-0.35, 0.35, fbm(x / 11.0, 6.7, 2, seed=149)))
    near = near + hide * lip_hide_profile(s)
    wf = np.maximum(smoothstep(180.0, 250.0, y), smoothstep(300.0, 400.0, np.hypot(x, y)))
    return near * (1.0 - wf) + swale_v4(y) * wf


# The photo's nearer, lower spur: a tan ridge running down-left from below the summit,
# in front of the main face, with shaded hollows either side. It stays below the skyline.
SPUR_P0 = np.array([-380.0, 2150.0])      # upper end (real metres)
SPUR_P1 = np.array([-980.0, 1420.0])      # lower end
SPUR_HEIGHT, SPUR_WIDTH = 42.0, 120.0


def left_spur(x, y):
    x = np.asarray(x, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    d = SPUR_P1 - SPUR_P0
    L2 = float(d @ d)
    u = ((x - SPUR_P0[0]) * d[0] + (y - SPUR_P0[1]) * d[1]) / L2
    uc = np.clip(u, 0, 1)
    px = SPUR_P0[0] + uc * d[0]; py = SPUR_P0[1] + uc * d[1]
    dist = np.hypot(x - px, y - py)
    w = SPUR_WIDTH * (1 + 0.35 * fbm(x / 300.0, y / 300.0, 2, seed=97))
    amp = SPUR_HEIGHT * smoothstep(-0.05, 0.12, u) * smoothstep(1.05, 0.75, u) * (1 - 0.35 * uc)
    return amp * np.exp(-(dist / w) ** 2)


def hill_face(x, y):
    """1 on the open hill faces, 0 on the valley floor and beyond the crest (real x, y)."""
    ys = np.asarray(y, dtype=np.float64) / S
    return smoothstep(250, 900, ys) * smoothstep(1.02, 0.75, np.asarray(y) / ridge_distance_y(x))


def normal(x, y, eps=0.5):
    hx = (height(x + eps, y) - height(x - eps, y)) / (2 * eps)
    hy = (height(x, y + eps) - height(x, y - eps)) / (2 * eps)
    n = np.stack([-hx, -hy, np.ones_like(hx)], -1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def slope_deg(x, y):
    return np.degrees(np.arccos(np.clip(normal(x, y)[..., 2], -1, 1)))


if __name__ == '__main__':  # quick sanity print (run with Blender's python)
    xs = np.array([-800, -520, -200, 0, 200, 600, 1200])
    print('ridge y', np.round(ridge_distance_y(xs)))
    print('ridge h', np.round(ridge_height(xs)))
    print('crest z', np.round(height(xs, ridge_distance_y(xs))))
    for y in (0, 10, 17.5, 30, 100, 300, 600, 1000):
        print(y, np.round(height(np.array([-50, 0, 50]), np.full(3, y)), 2))
    el = np.degrees(np.arctan2(height(xs, ridge_distance_y(xs)) - 1.6, np.hypot(xs, ridge_distance_y(xs))))
    print('ridge elevation deg', np.round(el, 2))
