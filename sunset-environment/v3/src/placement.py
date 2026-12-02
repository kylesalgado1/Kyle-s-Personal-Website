"""Where things go: neighbourhood streets, houses, trees, shrubs and ground cover.

Every function returns plain placement records (no Blender objects), so the
layout is deterministic, testable, and cheap to tweak.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

import terrain as T

CAM = np.array([0.0, 0.0])
VIEW_HALF_ANGLE = math.radians(48)  # widest web view: 14 deg look-around + 21:9 half-FOV, plus margin


@dataclass
class Street:
    y0: float
    amp: float
    wavelength: float
    phase: float
    x_min: float
    x_max: float
    width: float = 10.0

    def y(self, x):
        return self.y0 + self.amp * np.sin(np.asarray(x) / self.wavelength + self.phase)

    def tangent(self, x):
        dy = self.amp / self.wavelength * np.cos(np.asarray(x) / self.wavelength + self.phase)
        t = np.stack([np.ones_like(dy), dy], -1)
        return t / np.linalg.norm(t, axis=-1, keepdims=True)


@dataclass
class Placement:
    kind: str                 # 'house' | 'tree' | 'cover' | 'prop'
    asset: tuple              # library key, e.g. ('mediterranean_2story', seed, 'near')
    x: float
    y: float
    z: float
    rot: float = 0.0
    scale: float = 1.0
    tint: tuple = (1.0, 1.0, 1.0)
    extra: dict = field(default_factory=dict)


def azimuth(x, y):
    return np.arctan2(np.asarray(x), np.asarray(y))


def in_view(x, y, margin=0.0):
    return np.abs(azimuth(x, y)) < VIEW_HALF_ANGLE + margin


def lod_for(distance, near=110.0, mid=330.0):
    return 'near' if distance < near else 'mid' if distance < mid else 'far'


# ------------------------------------------------------------------ streets
def streets(seed=3) -> list[Street]:
    """Contour-following streets that curve like a real hillside subdivision."""
    rng = np.random.default_rng(seed)
    out = []
    for i, y0 in enumerate(np.array([104, 170, 240, 314, 392, 474, 558, 642]) * T.S):
        half = min(150 + 1.05 * y0, y0 * math.tan(math.radians(46)))
        out.append(Street(y0=float(y0) + rng.uniform(-8, 8), amp=rng.uniform(20, 40), wavelength=rng.uniform(200, 350),
                          phase=rng.uniform(0, 6.28), x_min=-half * rng.uniform(0.85, 1.0),
                          x_max=half * rng.uniform(0.85, 1.0)))
    return out


def hood_limit_height(x):
    """Houses stop where the hills get steep (the woodland/grass begins)."""
    return 70 + 16 * np.sin(np.asarray(x) / 310.0 + 0.8)


def hood_edge_y(x):
    """Distance (y) where the subdivision ends: the last contour street (~1030 m) plus its
    back lots. Beyond it the lower hill is oak woodland (photo), up to the open grass."""
    x = np.asarray(x, dtype=np.float64)
    return 1075 + 45 * np.sin(x / 260.0 + 1.9) + 25 * np.sin(x / 97.0)


# ------------------------------------------------------------------- houses
STYLE_WEIGHTS = {'mediterranean_2story': 0.17, 'sided_2story': 0.40, 'ranch_1story': 0.33,
                 'mediterranean_1story': 0.10}   # hillside roofs are mostly composition shingle


def houses(street_list, seed=11, styles=None):
    rng = np.random.default_rng(seed)
    styles = styles or list(STYLE_WEIGHTS)
    weights = np.array([STYLE_WEIGHTS.get(s, 0.1) for s in styles]); weights /= weights.sum()
    out = []
    house_id = 0
    for si, st in enumerate(street_list):
        for side in (-1, 1):          # -1 = downhill side (faces away), +1 = uphill side (faces camera)
            x = st.x_min + rng.uniform(0, 12)
            while x < st.x_max:
                lot_w = rng.uniform(20, 30)
                if rng.random() < 0.14:            # open lot / grove
                    x += lot_w; continue
                if si == 0 and side < 0 and abs(x) < 50:   # keep a view gap in the nearest row
                    x += lot_w; continue
                t = st.tangent(x)
                nrm = np.array([-t[1], t[0]])        # points toward +Y
                setback = 5.0 + 8.5 + rng.uniform(-2, 4)
                cx = float(x + nrm[0] * side * setback)
                cy = float(st.y(x) + nrm[1] * side * setback)
                # seat on the highest ground under the footprint; the skirt covers the fall
                ox = np.array([-7, 0, 7, -7, 0, 7, -7, 0, 7], float)
                oy = np.array([-6, -6, -6, 0, 0, 0, 6, 6, 6], float)
                z = float(np.max(T.height(cx + ox, cy + oy))) + 0.05
                d = math.hypot(cx, cy)
                if z > hood_limit_height(cx) or not in_view(cx, cy, 0.05) or cy < 120:
                    x += lot_w; continue
                style = rng.choice(styles, p=weights)
                if si == 0 and cx < 0 and rng.random() < 0.6 and 'mediterranean_2story' in styles:
                    style = 'mediterranean_2story'       # the photo's near-left tile-roof houses
                lod = lod_for(d, near=165.0, mid=700.0)
                # near houses are unique; farther ones come from a pool of seeds
                hseed = house_id if lod == 'near' else int(rng.integers(0, 14)) + 1000
                rot = math.atan2(t[1], t[0]) + (0.0 if side > 0 else math.pi)
                rot += rng.uniform(-0.12, 0.12)
                if rng.random() < 0.12:                   # corner lots turn side-on to the view
                    rot += rng.choice([-1, 1]) * math.pi / 2
                out.append(Placement('house', (str(style), int(hseed), lod), cx, cy, z, rot,
                                     extra={'street': si, 'side': side, 'lot_w': lot_w}))
                house_id += 1
                x += lot_w
    return out


# -------------------------------------------------------------------- trees
def yard_trees(house_list, seed=21):
    """Trees and shrubs in yards and along streets around each house."""
    rng = np.random.default_rng(seed)
    out = []
    for h in house_list:
        far = h.asset[2] == 'far'
        n = rng.choice([0, 1, 1, 2, 2] if far else [1, 2, 2, 3, 3, 4])
        c, s = math.cos(h.rot), math.sin(h.rot)
        for _ in range(n):
            # local offsets: back yard (+y local), side yards, front corner
            spot = rng.choice(['back', 'back', 'side', 'front'])
            if spot == 'back':
                lx, ly = rng.uniform(-10, 10), rng.uniform(11, 17)
            elif spot == 'side':
                lx, ly = rng.choice([-1, 1]) * rng.uniform(9, 12), rng.uniform(-6, 8)
            else:
                lx, ly = rng.uniform(-9, 9), rng.uniform(-13, -9)
            x = h.x + lx * c - ly * s
            y = h.y + lx * s + ly * c
            r = rng.random()
            species = ('coast_live_oak' if r < 0.38 else 'street_tree' if r < 0.70 else
                       'monterey_pine' if r < 0.80 else 'italian_cypress' if r < 0.88 else 'yard_shrub')
            if math.hypot(x, y) < 260 and abs(math.atan2(x, y)) < 0.3 and species in (
                    'monterey_pine', 'italian_cypress', 'coast_live_oak'):
                species = 'street_tree' if rng.random() < 0.5 else 'yard_shrub'
            out.append(_tree(species, x, y, rng))
    return out


def grove_trees(street_list, seed=31):
    """Dense groves: along the top of the neighbourhood and in pockets between streets."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(3400):
        x = rng.uniform(-1400, 1400); y = rng.uniform(150, 1900)
        if not in_view(x, y, 0.05):
            continue
        z = T.height(x, y)
        edge = float(hood_edge_y(x))
        # oak woodland on the lower hill, from the last back yards up into the gully mouths
        belt = T.smoothstep(edge - 40, edge + 40, y) * float(T.smoothstep(lw_top(x) + 60, lw_top(x) - 120, y))
        belt *= 0.55 + 0.45 * (T.fbm(x / 120, y / 160, 3, seed=79) > -0.1)
        pocket = 0.18 * (T.fbm(x / 90, y / 90, 3, seed=77) > 0.25) * (y < edge)
        if rng.random() > 0.42 * belt + pocket:
            continue
        # keep streets clear
        if any(abs(y - float(s.y(x))) < 7 and s.x_min < x < s.x_max for s in street_list):
            continue
        sp = 'coast_live_oak' if rng.random() < 0.7 else ('monterey_pine' if rng.random() < 0.5 else 'street_tree')
        out.append(_tree(sp, x, y, rng))
    return out


def lw_top(x):
    """Upper limit (y) of the lower-hill woodland: where the open grass face begins."""
    x = np.asarray(x, dtype=np.float64)
    return hood_edge_y(x) + 520 + 120 * np.sin(x / 340.0 + 0.3)


def hill_trees(oaks_xyr, max_count=60, seed=41):
    """3D trees for a subset of the oaks painted on the hills (silhouettes, parallax).
    Only the lower slopes: in the photo the upper grass carries no tree silhouettes,
    only scrub (painted into the hill texture)."""
    rng = np.random.default_rng(seed)
    x, y, r = oaks_xyr[:, 0], oaks_xyr[:, 1], oaks_xyr[:, 2]
    low = T.height(x, y) < 0.55 * T.ridge_height(x)
    vis = in_view(x, y, 0.0) & (np.hypot(x, y) < 4200) & low
    idx = np.where(vis)[0]
    if len(idx) > max_count:
        # prefer the nearer ones
        d = np.hypot(x[idx], y[idx])
        p = 1.0 / (d / 600.0 + 0.5); p /= p.sum()
        idx = rng.choice(idx, size=max_count, replace=False, p=p)
    out = []
    for i in idx:
        t = _tree('coast_live_oak', float(x[i]), float(y[i]), rng)
        t.scale = float(np.clip(r[i] / 6.0, 0.7, 1.35))
        out.append(t)
    return out


def foreground_shrubs(seed=51):
    """Sparse volunteer saplings on the vacant lot; scattered scrub in the field
    beyond the road (as in the photo: small plants, nothing that walls off the view)."""
    rng = np.random.default_rng(seed)
    out = []
    n = 0
    while n < 9:
        a = rng.uniform(-1.15, 1.15); r = rng.uniform(5.0, 13.0)
        x, y = r * math.sin(a), r * math.cos(a)
        if y > T.road_center_y(x) - T.ROAD_HALF_WIDTH - 1.5 or abs(a) < 0.12:
            continue
        p = _tree('scrub_sapling', x, y, rng)
        p.scale = float(rng.uniform(0.42, 0.72))   # v3: knee-to-waist high, as in the photo
        out.append(p); n += 1
    # beyond the road: scattered coyote brush / volunteers in the dry field
    for _ in range(40):
        x = rng.uniform(-120, 140); y = rng.uniform(T.road_center_y(x) + 8, 150)
        if abs(math.atan2(x, y)) < 0.08 and y < 70:
            continue
        sp = str(rng.choice(['chaparral_shrub', 'chaparral_shrub', 'scrub_sapling']))
        p = _tree(sp, x, y, rng)
        p.scale = float(rng.uniform(0.6, 1.0))
        out.append(p)
    return out


def _tree(species, x, y, rng):
    d = math.hypot(x, y)
    return Placement('tree', (species, None, lod_for(d, near=70.0, mid=160.0)), float(x), float(y),
                     float(T.height(x, y)) - 0.05, float(rng.uniform(0, 6.283)), float(rng.uniform(0.82, 1.18)),
                     tint=tuple(float(v) for v in (rng.uniform(0.85, 1.1), rng.uniform(0.88, 1.08), rng.uniform(0.85, 1.05))))


# --------------------------------------------------------------- ground cover
def cover_zone(x, y):
    """'lot' (viewer's side of the road), 'roadside' (road margins), 'field' (beyond)."""
    rc = T.road_center_y(x)
    near_edge = rc - T.ROAD_HALF_WIDTH
    far_edge = rc + T.ROAD_HALF_WIDTH + 1.6      # past curb + apron
    if y < near_edge - 2.5:
        return 'lot'
    if y < near_edge - 0.3 or (far_edge < y < far_edge + 2.5):
        return 'roadside'
    if y >= far_edge + 2.5:
        return 'field'
    return None                                   # on the asphalt / curb


def ground_cover(kinds: dict, seed=61, thin_radius=7.5, max_r=120.0, field_y_max=140.0):
    """Scatter ground cover by zone density, thinned with distance for the budget.

    kinds: {kind: {'variants': n, 'density_per_m2': {zone: d} or d, 'max_distance_m': m}}
    Thinning keeps everything within ``thin_radius`` and a falling fraction
    beyond (screen-space density stays roughly even).
    """
    rng = np.random.default_rng(seed)
    out = []
    half = math.radians(66)
    for kind, info in kinds.items():
        dens = info.get('density_by_habitat', info.get('density_per_m2', 0.3))
        if not isinstance(dens, dict):
            dens = {'lot': float(dens), 'roadside': float(dens), 'field': float(dens)}
        nvar = int(info.get('variants', 1))
        rmax = min(float(info.get('max_distance_m', 60)), max_r)
        cheap = kind == 'grass_patch'
        dmax = max(dens.values())
        if dmax <= 0:
            continue
        area = 0.5 * (rmax ** 2 - 1.2 ** 2) * 2 * half
        n = int(dmax * area)
        r = np.sqrt(rng.uniform(1.2 ** 2, rmax ** 2, n))        # area-uniform
        a = rng.uniform(-half, half, n)
        x, y = r * np.sin(a), r * np.cos(a)
        keep_p = (np.minimum(1.0, (18.0 / np.maximum(r, 1e-3)) ** 1.6) if cheap
                  else np.minimum(1.0, (thin_radius / np.maximum(r, 1e-3)) ** 1.7))
        u = rng.random(n); u2 = rng.random(n)
        for i in range(n):
            if u[i] > keep_p[i]:
                continue
            zone = cover_zone(x[i], y[i])
            if zone is None or (zone == 'field' and (y[i] > field_y_max or abs(x[i]) > 200)):
                continue
            dz = dens.get(zone, 0.0) / dmax
            if (kind == 'grass_patch' and zone == 'roadside' and y[i] > T.road_center_y(x[i])
                    and abs(x[i]) <= 200):
                dz = dens.get('field', 0.0) / dmax   # v3: the field's grass runs down to the far curb
            if zone == 'field':   # v3: patchy, like the photo's bank (bare orange soil between tufts)
                dz *= float(0.25 + 0.75 * T.smoothstep(-0.55, -0.1, T.fbm(x[i] / 16.0, y[i] / 9.0, 3, seed=91)))
            if u2[i] > dz:
                continue
            out.append(_cover(kind, nvar, float(x[i]), float(y[i]), rng,
                              max_rot=math.radians(float(info.get('max_rotation_deg', 180)))))
    return out


def _cover(kind, nvar, x, y, rng, max_rot=math.pi):
    # cards face -Y; turn them toward the viewer, then jitter within the allowed range
    face = 0.0 if max_rot >= math.pi else -math.atan2(x, y)
    rot = face + float(rng.uniform(-max_rot, max_rot))
    return Placement('cover', (kind, int(rng.integers(0, nvar))), float(x), float(y),
                     float(T.height(x, y)) - 0.01, rot, float(rng.uniform(0.8, 1.2)),
                     tint=tuple(float(v) for v in (rng.uniform(0.88, 1.1), rng.uniform(0.88, 1.06), rng.uniform(0.85, 1.05))))
