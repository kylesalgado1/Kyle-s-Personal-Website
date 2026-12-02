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
# v4: valley streets (first 8, as in v3) plus hillside streets on the foothills (terrain.FOOT_A).
VALLEY_STREETS = np.array([104, 170, 240, 314, 392, 474, 558, 642]) * T.S
HILL_STREETS = np.array([1150, 1265, 1380, 1495, 1610, 1725, 1840, 1955, 2070], float)


def streets(seed=3) -> list[Street]:
    """Contour-following streets that curve like a real hillside subdivision."""
    rng = np.random.default_rng(seed)
    out = []
    for i, y0 in enumerate(VALLEY_STREETS):
        half = min(150 + 1.05 * y0, y0 * math.tan(math.radians(46)))
        out.append(Street(y0=float(y0) + rng.uniform(-8, 8), amp=rng.uniform(20, 40), wavelength=rng.uniform(200, 350),
                          phase=rng.uniform(0, 6.28), x_min=-half * rng.uniform(0.85, 1.0),
                          x_max=half * rng.uniform(0.85, 1.0)))
    hr = np.random.default_rng(seed + 100)   # separate stream: the valley layout stays as in v3
    for y0 in HILL_STREETS:
        half = y0 * math.tan(math.radians(47))
        # hillside streets wind more (they follow the folds of the slope)
        out.append(Street(y0=float(y0) + hr.uniform(-15, 15), amp=hr.uniform(25, 55), wavelength=hr.uniform(150, 260),
                          phase=hr.uniform(0, 6.28), x_min=-half, x_max=half))
    return out


# Upper limit (z, metres) of the houses across the view: the photo's roofs climb to ~4 deg above
# the horizon on the left and centre, ~3.3 deg on the right, and stay well below the low right
# shoulder beyond the photo's frame.
_LIM_X = np.array([-2500, -1500, -900, -600, -300, 0, 300, 600, 900, 1500, 2500], float)
_LIM_Z = np.array([150, 150, 146, 142, 135, 124, 112, 88, 62, 50, 50], float)


def hood_limit_height(x):
    """Houses stop where the hills get steep (the woodland/grass begins)."""
    x = np.asarray(x, dtype=np.float64)
    return np.interp(x, _LIM_X, _LIM_Z) + 7 * np.sin(x / 310.0 + 0.8) + 4 * np.sin(x / 97.0 + 2.0)


_EDGE_X = np.arange(-3000.0, 3000.1, 20.0)
_EDGE_TABLE = None


def hood_edge_y(x):
    """Distance (y) where the subdivision ends: where the ground first rises above
    hood_limit_height beyond the valley (v4: on the foothills, ~1.7-2.1 km). Beyond it the
    hill carries a belt of oak woodland up to the open grass (lw_top)."""
    global _EDGE_TABLE
    if _EDGE_TABLE is None:
        ys = np.arange(900.0, 2800.1, 10.0)
        X, Y = np.meshgrid(_EDGE_X, ys)
        above = T.height(X, Y) > hood_limit_height(X)
        first = np.where(above.any(0), above.argmax(0), len(ys) - 1)
        e = ys[first]
        k = np.exp(-0.5 * (np.arange(-6, 7) * 20.0 / 40.0) ** 2); k /= k.sum()
        _EDGE_TABLE = np.convolve(np.pad(e, 6, mode='edge'), k, mode='valid')
    return np.interp(np.asarray(x, dtype=np.float64), _EDGE_X, _EDGE_TABLE)


# ------------------------------------------------------------------- houses
XFAR_DIST = 1250.0   # houses beyond this use the 'xfar' massing LOD (about half the far LOD's triangles)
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
                hz = T.height(cx + ox, cy + oy)
                z = float(np.max(hz)) + 0.05
                d = math.hypot(cx, cy)
                if z > hood_limit_height(cx) or not in_view(cx, cy, 0.05) or cy < 120:
                    x += lot_w; continue
                # hillside lots: the 3 m foundation skirt covers ~13 deg of fall across the footprint
                if si >= len(VALLEY_STREETS) and float(np.max(hz) - np.min(hz)) > 2.8:
                    x += lot_w; continue
                style = rng.choice(styles, p=weights)
                if si == 0 and cx < 0 and rng.random() < 0.6 and 'mediterranean_2story' in styles:
                    style = 'mediterranean_2story'       # the photo's near-left tile-roof houses
                if si == 0 and side > 0 and 10 < cx < 40:
                    style = 'ranch_1story'   # v5: photo right: no two-storey rises behind the first row
                lod = lod_for(d, near=165.0, mid=700.0)
                if d > XFAR_DIST:
                    lod = 'xfar'
                # near houses are unique; farther ones come from a pool of seeds
                hseed = house_id if lod == 'near' else int(rng.integers(0, 14)) + 1000
                rot = math.atan2(t[1], t[0]) + (0.0 if side > 0 else math.pi)
                rot += rng.uniform(-0.12, 0.12)
                if rng.random() < 0.12:                   # corner lots turn side-on to the view
                    rot += rng.choice([-1, 1]) * math.pi / 2
                extra = {'street': si, 'side': side, 'lot_w': lot_w, 'fall': float(np.max(hz) - np.min(hz))}
                if si == 0:
                    z = first_row_seat(hz)
                    extra['first_row'] = FIRST_ROW_PAINT + house_id      # v5 first-row paint (own stream)
                    if side > 0 and DARK_ROOF_X[0] < cx < DARK_ROOF_X[1]:
                        extra['dark_roof'] = True    # v6: the photo's dark roofs behind the bank's fence line
                    if side > 0 and -40 < cx < -15 and style == 'mediterranean_2story':
                        # the photo's tile-roofed house: it shows no garage doors, so it turns its back
                        # (its yard trees and fence keep the street-facing frame, rot0)
                        extra['hero'] = extra['clear_front'] = True
                        extra['rot0'] = rot
                        rot += HERO_TURN
                out.append(Placement('house', (str(style), int(hseed), lod), cx, cy, z, rot, extra=extra))
                house_id += 1
                x += lot_w
    out += first_row_fill(street_list[0], seed + 97)
    return out


# v5 first row (street 0). Its downhill lots back onto the bank beyond the road behind one
# continuous back fence (FIRST_ROW_BACK from street 0's centre line); every street-0 house gets the
# first-row paint (houses.make_house(first_row=...): its own stream, the plans are unchanged).
FIRST_ROW_PAINT = 2000
# the photo's tile-roofed house shows its back (no garage doors); v6: seen corner-on (v5's dead-frontal
# pi read as a flat box), turned clockwise: its wing stays out of street 0's carriageway (5.3 m from the
# centre line, v5's back wall 5.6 m; a counter-clockwise turn swings the wing 1.7 m into it)
HERO_TURN = math.pi - math.radians(16.0)
FIRST_ROW_BACK = 30.5     # street 0 centre line -> its downhill lots' back fence (setback + yard)
SEAT_MEAN_FALL = 1.0      # lots falling more than this across the footprint: seated on the mean ground
# The photo's right side shows, just beyond the bank, the backs of one-storey houses behind their
# grey back fence, with a bushy yard tree between them (match view: house cols ~800-900, tree
# ~900-1020, next house from ~1040). v4 kept the whole |x| < 50 stretch of the first row's downhill
# side empty; these lots fill its right half (the left half stays open: the photo's tile-roofed house
# across street 0). Own random stream, appended after every other house, so the rest of the town
# (and everything placed from it) is unchanged.
FILL_LOTS = ((11.5, 23.0), (35.5, 23.0))     # (lot centre x, lot width) on street 0's downhill side
FILL_STYLES = ('ranch_1story', 'mediterranean_1story')
# v6: the photo's right shows dark slate roofs over the bank's fence line (match rows 760-810 ~50): the
# fill lots and street 0's uphill lots behind them (x in this range) get houses.DARK_ROOF colours
DARK_ROOF_X = (10.0, 40.0)


def first_row_seat(hz):
    """Seat of a first-row house: the highest ground under the footprint (as everywhere), or, on
    a lot falling more than SEAT_MEAN_FALL, the mean ground (a cut pad: less stem wall shows)."""
    hz = np.asarray(hz, np.float64)
    if float(hz.max() - hz.min()) > SEAT_MEAN_FALL:
        return float(hz.mean()) + 0.05
    return float(hz.max()) + 0.05


def fill_seat(hz):
    """v6: the fill lots are pads cut into the bank's terrace, seated on their highest ground (not
    first_row_seat's mean): the photo shows the backs' windows over the fence (v5's mean seat let the
    fence and the mound cut them at sill height)."""
    return float(np.max(hz)) + 0.05


def first_row_fill(st, seed):
    rng = np.random.default_rng(seed)
    out = []
    for i, (lx, lot_w) in enumerate(FILL_LOTS):
        x = lx + rng.uniform(-1.5, 1.5)
        t = st.tangent(x)
        nrm = np.array([-t[1], t[0]])
        setback = 13.5 + rng.uniform(-1.0, 1.5)
        cx = float(x - nrm[0] * setback)
        cy = float(st.y(x) - nrm[1] * setback)
        ox = np.array([-7, 0, 7, -7, 0, 7, -7, 0, 7], float)
        oy = np.array([-6, -6, -6, 0, 0, 0, 6, 6, 6], float)
        hz = T.height(cx + ox, cy + oy)
        style = FILL_STYLES[i % len(FILL_STYLES)]
        rot = math.atan2(t[1], t[0]) + math.pi + rng.uniform(-0.08, 0.08)
        out.append(Placement('house', (style, 3000 + i, 'near'), cx, cy, fill_seat(hz), rot,
                             extra={'street': 0, 'side': -1, 'lot_w': lot_w, 'fill': True, 'dark_roof': True,
                                    'fall': float(np.max(hz) - np.min(hz)), 'first_row': FIRST_ROW_PAINT + 900 + i}))
    return out


def first_row_back_y(x, st=None):
    """y of the back fence line of street 0's downhill lots (they back onto the bank)."""
    st = st or streets()[0]
    return st.y(x) - FIRST_ROW_BACK


_FR_RUNS = None


def first_row_fence_runs():
    """Runs of street 0's downhill lots (lot centres less than 40 m apart): [(x0, x1, [lot x...])].
    The back fence spans x0..x1; the field ends at the fence there (and at 140 m elsewhere)."""
    global _FR_RUNS
    if _FR_RUNS is None:
        hs = houses(streets())
        xs = sorted(h.x for h in hs if h.extra.get('street') == 0 and h.extra.get('side') == -1)
        runs, cur = [], [xs[0]]
        for x in xs[1:]:
            if x - cur[-1] < 40.0:
                cur.append(x)
            else:
                runs.append(cur); cur = [x]
        runs.append(cur)
        _FR_RUNS = [(r[0] - 12.5, r[-1] + 12.5, r) for r in runs]
    return _FR_RUNS


# -------------------------------------------------------------------- trees
# v5 polish: v5's near field lifted the first rows' lots on the right by 1.3-3.3 m; out there (beyond
# the photo's frame) a tall conifer on lifted ground, which stands against the sky in the look-around
# views, keeps v4's crown top: extra['lift'] (metres), its scale drops by lift / (its mesh's height) in
# build_scene.build_vegetation, where the variant is drawn
LIFT_KEEP_TOP_AZ = 0.3       # |azimuth| (rad) beyond which the rule applies
LIFT_KEEP_TOP_MIN = 0.3      # metres of lift below which nothing changes
LIFT_KEEP_TOP_SPECIES = ('monterey_pine', 'italian_cypress')


def _keep_crown_top(p):
    if p.asset[0] in LIFT_KEEP_TOP_SPECIES and abs(math.atan2(p.x, p.y)) >= LIFT_KEEP_TOP_AZ:
        lift = float(T.near_field_lift(p.x, p.y))
        if lift > LIFT_KEEP_TOP_MIN:
            p.extra['lift'] = lift
    return p


def yard_trees(house_list, seed=21):
    """Trees and shrubs in yards and along streets around each house."""
    rng = np.random.default_rng(seed)
    out = []
    for h in house_list:
        far = h.asset[2] in ('far', 'xfar')
        n = rng.choice([0, 1, 1, 2, 2] if far else [1, 2, 2, 3, 3, 4])
        rr = h.extra.get('rot0', h.rot)
        c, s = math.cos(rr), math.sin(rr)
        for _ in range(n):
            # local offsets: back yard (+y local), side yards, front corner
            spot = rng.choice(['back', 'back', 'side', 'front'])
            if spot == 'back':
                lx, ly = rng.uniform(-10, 10), rng.uniform(11, 17)
            elif spot == 'side':
                lx, ly = rng.choice([-1, 1]) * rng.uniform(9, 12), rng.uniform(-6, 8)
            else:
                lx, ly = rng.uniform(-9, 9), rng.uniform(-13, -9)
            x = x0 = h.x + lx * c - ly * s
            y = y0 = h.y + lx * s + ly * c
            if spot == 'front' and h.extra.get('clear_front'):
                # v5: the photo's tile-roofed house stands in the clear (no draw changes: the tree
                # moves to the house's left side yard, where the photo shows dark trees)
                lx, ly = -(9.5 + 0.6 * abs(lx)), ly + 11.0
                x, y = h.x + lx * c - ly * s, h.y + lx * s + ly * c
            r = rng.random()
            species = ('coast_live_oak' if r < 0.38 else 'street_tree' if r < 0.70 else
                       'monterey_pine' if r < 0.80 else 'italian_cypress' if r < 0.88 else 'yard_shrub')
            if math.hypot(x0, y0) < 260 and abs(math.atan2(x0, y0)) < 0.3 and species in (
                    'monterey_pine', 'italian_cypress', 'coast_live_oak'):
                species = 'street_tree' if rng.random() < 0.5 else 'yard_shrub'
            out.append(_keep_crown_top(_tree(species, x, y, rng)))
    return out


def fill_yard_trees(fill_houses, seed=23):
    """v5: trees of the first-row fill lots: the photo's bushy tree left of the pole (a low, broad
    oak on the bank just outside the back fence, its crown reaching down to the crest) and a
    smaller tree or shrub in each back yard."""
    rng = np.random.default_rng(seed)
    out = []
    hs = sorted(fill_houses, key=lambda h: h.x)
    for i, h in enumerate(hs):
        c, s = math.cos(h.rot), math.sin(h.rot)
        if i + 1 < len(hs):     # between this lot and the next, on the bank outside the fence
            n = hs[i + 1]
            x = 0.5 * (h.x + n.x) - 6.0 + rng.uniform(-1.0, 1.0)   # photo: cols ~900-1020, left of the pole
            y = float(first_row_back_y(x)) - rng.uniform(2.0, 3.0)
            p = _tree('coast_live_oak', x, y, rng)
            p.scale = float(rng.uniform(0.48, 0.54))   # photo: a ~4.5 m bushy crown
            p.tint = tuple(min(1.0, 1.12 * float(v)) for v in p.tint)   # lifted: not a near-black blob at dusk
            out.append(p)
        lx, ly = rng.uniform(-6, 6), rng.uniform(10, 14)          # back yard (local +y)
        out.append(_tree(str(rng.choice(['street_tree', 'yard_shrub'])), h.x + lx * c - ly * s,
                         h.y + lx * s + ly * c, rng))
    return out


def hero_trees(house_list, seed=73):
    """v5: the photo's dark trees just left of its tile-roofed house (an oak and a smaller tree),
    and a yard tree at the low end of a first-row house near the view centre whose lot falls away
    (it breaks up the exposed stem wall)."""
    rng = np.random.default_rng(seed)
    out = []
    for h in house_list:
        if (h.extra.get('street') == 0 and not h.extra.get('hero') and h.extra.get('fall', 0.0) > SEAT_MEAN_FALL
                and abs(math.atan2(h.x, h.y)) < 0.15):
            lo = -1.0 if float(T.height(h.x - 7.0, h.y)) < float(T.height(h.x + 7.0, h.y)) else 1.0
            p = _tree('street_tree', h.x + lo * 8.5, h.y - 4.0, rng)
            p.scale = float(rng.uniform(0.7, 0.8))
            out.append(p)
        if not h.extra.get('clear_front'):
            continue
        rr = h.extra.get('rot0', h.rot)
        cr, sr = math.cos(rr), math.sin(rr)
        for (lx, ly, sp, sc, lock) in ((-13.0, 3.0, 'coast_live_oak', 1.0, None),
                                       (-18.5, -4.0, 'street_tree', 0.9, 'mid'),
                                       (12.5, -1.0, 'street_tree', 0.95, 'mid'),    # photo: dark trees and
                                       (10.0, -5.5, 'yard_shrub', 1.1, None)):      # bushes on its right
            p = _tree(sp, h.x + lx * cr - ly * sr, h.y + lx * sr + ly * cr, rng)
            p.scale = sc
            if lock:
                p.extra['lod_lock'] = lock
            out.append(p)
    return out


# v5 polish: left of the view centre the hollow lets the camera see down into the open ground between
# the backs of street 0's uphill lots and street 1's downhill lots (~75 m deep): a flat, blank tan plane
# beside the tile-roofed house. The photo's middle distance there is dark trees between the rows: a
# loose greenbelt of oaks and street trees, with shrubs along the back fences
# (build_scene.build_hollow_fences).
HOLLOW_GREEN_AZ = (-0.66, 0.02)   # azimuth window (rad) where the hollow shows that ground
HOLLOW_GREEN_STEP = 22.0          # metres between the greenbelt's trees along the rows (jittered)
HOLLOW_BACK = 30.5                # street centre line -> the lots' back line (as FIRST_ROW_BACK)


def hollow_trees(street_list, seed=79):
    rng = np.random.default_rng(seed)
    st0, st1 = street_list[0], street_list[1]
    out = []
    x = -200.0
    while x < 30.0:
        xx = x + float(rng.uniform(-7.0, 7.0))
        yb0, yb1 = float(st0.y(xx)) + HOLLOW_BACK, float(st1.y(xx)) - HOLLOW_BACK
        yy = float(rng.uniform(yb0 + 8.0, yb1 - 8.0))
        sp = 'coast_live_oak' if rng.random() < 0.6 else 'street_tree'
        sc = float(rng.uniform(0.8, 1.05))
        shrubs = [(xx + float(rng.uniform(-9.0, 9.0)), yb + d) for yb, d in ((yb0, 1.6), (yb1, -1.6))]
        if HOLLOW_GREEN_AZ[0] < math.atan2(xx, yy) < HOLLOW_GREEN_AZ[1]:
            p = _tree(sp, xx, yy, rng)
            p.scale = sc
            p.extra['lod_lock'] = 'mid'
            out.append(p)
            for (sx, sy) in shrubs:
                q = _tree('yard_shrub', sx, sy, rng)
                q.scale = float(rng.uniform(0.9, 1.3))
                out.append(q)
        x += HOLLOW_GREEN_STEP
    return out


def grove_trees(street_list, seed=31):
    """Dense groves: along the top of the neighbourhood and in pockets between streets."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(4600):
        x = rng.uniform(-1700, 1700); y = rng.uniform(150, 2500)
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
    """Upper limit (y) of the woodland belt above the houses: where the open grass face begins."""
    x = np.asarray(x, dtype=np.float64)
    return hood_edge_y(x) + 170 + 70 * np.sin(x / 340.0 + 0.3)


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


def foreground_shrubs(seed=51, avoid=()):
    """Sparse volunteer saplings on the vacant lot; scattered scrub in the field
    beyond the road (as in the photo: small plants, nothing that walls off the view).
    v5: field scrub within 10 m of a house (``avoid``: house placements) is dropped after its draws."""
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
    # beyond the road: coyote brush in clumps on the dry bank (v5: replaces 40 uniformly
    # scattered shrubs, a third of which stood hidden behind the field's lip)
    scrub = field_scrub()
    if len(avoid):
        hx = np.array([h.x for h in avoid]); hy = np.array([h.y for h in avoid])
        scrub = [p for p in scrub if float(np.min(np.hypot(hx - p.x, hy - p.y))) >= 10.0]
    return out + scrub


# ------------------------------------------------------------ the dry field
# v5: the field beyond the road is a dry bank, not a mown strip. Everything there is driven by
# world-space patch fields (independent of the terrain shape), and every placement is culled
# against the terrain as seen from the fixed camera (it only rotates), so the same code serves a
# swale (today: the ground beyond y ~75-80 m is hidden behind the field's lip) or a bank that
# faces the viewer up to the fence.
CAM_Z = 1.62
FIELD_Y_MAX = 140.0          # top of the field where no first-row back fence closes it
BANK_BOOST = 1.5             # grass density on the bank's face (seen face-on, so less ground per pixel)
FIELD_X_MAX = 200.0
_VIS_TABLE = None


def _vis_table():
    """Running minimum of the terrain's depression angle (tan) along each camera ray."""
    global _VIS_TABLE
    if _VIS_TABLE is None:
        az = np.radians(np.arange(-72.0, 72.01, 0.2))
        rr = np.arange(6.0, 240.0, 0.5)
        A, R = np.meshgrid(az, rr, indexing='ij')
        Z = T.height(R * np.sin(A), R * np.cos(A))
        _VIS_TABLE = (az, rr, np.minimum.accumulate((CAM_Z - Z) / R, axis=1))
    return _VIS_TABLE


def visible_top(x, y, ztop, clear=1.5, margin=0.0):
    """True where a point at height ``ztop`` above (x, y) is not hidden by nearer terrain
    (terrain more than ``clear`` m in front of it) from the camera at (0, 0, CAM_Z)."""
    az, rr, run = _vis_table()
    x = np.asarray(x, np.float64); y = np.asarray(y, np.float64); ztop = np.asarray(ztop, np.float64)
    r = np.hypot(x, y)
    ia = np.clip(np.round((np.arctan2(x, y) - az[0]) / (az[1] - az[0])).astype(int), 0, len(az) - 1)
    ir = np.clip(np.searchsorted(rr, r - clear) - 1, 0, len(rr) - 1)
    return (CAM_Z - ztop) / np.maximum(r, 1e-3) <= run[ia, ir] - margin / np.maximum(r, 1e-3)


# v5 polish (field layer), measured on the photo-match view against the photo's halves:
CREST_TALL = 0.45            # standing straw along the bank's crest (its ragged top against the back fences)
CREST_TALL_AZ = (0.03, 0.09)  # ... only from where the photo shows it (az > 0.1): toward the hero view's
                              # centre it cut the one-storey backs at sill height
CREST_SHADE = 0.40           # photo: the crest band is a darker, duller straw than the face below (L68 vs 81)
CREST_SHADE_W = 3.5          # metres either side of the crest
BANK_BARE = 0.10             # soil left showing on the bank's face (photo: near-continuous pale straw)
# short straw on the lip / crest in azimuth trapezoids (rad): (window, share of standing straw turned
# short, height of the short straw there). The photo's strip in front of the tile-roofed house is
# low, pale straw whose top meets the house's base (the lip's own top hides street 0 there:
# terrain.LIP_HIDE); in the hero view's centre tall straw on the crest cut the one-storey backs at
# sill height
SHORT_STRAW = (((-0.43, -0.40, -0.130, -0.117), 0.95, 0.5),   # from the left houses (terrain.LIP_HIDE_LEFT) to the tile-roofed house
               ((-0.05, -0.03, 0.05, 0.10), 0.7, 1.0))
BANK_FACE_SHORT = 0.4        # the bank's face below the crest: share of standing straw turned to short, lodged straw
BANK_DARK_LIFT = 0.5         # the bank's face: its dark, weathered patches are paler (photo: a pale, mottled face)
STRIP_PALE = (1.0, 1.05, 1.09)   # left strip (no bank): paler straw (photo strip 97/75/60 vs v5 render 92/65/50)
STRIP_CONTRAST = 1.5         # ... and more mottled (its light and dark patches: x 1.5 the field's)


def field_habitat(x, y):
    """World-space patch fields of the dry field. Patches are narrow in y and wide in x on the
    ground, so they read as blotches (not 700 px streaks) at the field's grazing angle.
    tall: 0 lodged / grazed short .. 1 tall wild oat; bare: soil showing (inside short areas);
    stalk: clumps of dead mustard / fennel; tone: (n, 3) colour multiplier of the straw
    (sun-bleached vs dark, weathered patches)."""
    x = np.asarray(x, np.float64); y = np.asarray(y, np.float64)
    h = 0.60 * T.fbm(x / 6.5, y / 15.0, 3, seed=301) + 0.60 * T.fbm(x / 24.0, y / 36.0, 2, seed=302)
    # the verge along the far curb is kept short (mown shoulder): no standing wall at the curb
    # (on the bank, whose toe the photo shows in standing straw, only partly)
    s, sc, wb = T.bank_frame(x, y)
    verge = T.smoothstep(field_far_edge(x) + 1.0, field_far_edge(x) + 7.0, y)
    lo = 0.25 + 0.40 * wb
    tall = (0.5 + 0.5 * np.tanh(3.0 * (h + 0.04))) * (lo + (1.0 - lo) * verge)
    az = np.arctan2(x, np.maximum(y, 1.0))
    near_top = 1.0 - T.smoothstep(sc + 8.0, sc + 16.0, s)           # the lip (left) / the bank up to its crest
    low = np.ones_like(s)
    for (a0, a1, a2, a3), k, hk in SHORT_STRAW:
        w = T.smoothstep(a0, a1, az) * (1.0 - T.smoothstep(a2, a3, az)) * near_top
        tall = tall * (1.0 - k * w)
        low = low * (1.0 - (1.0 - hk) * w)
    tall = tall * (1.0 - BANK_FACE_SHORT * wb * T.smoothstep(sc - 1.0, sc - 5.0, s))
    # the bank's crest carries standing straw (its ragged top against the back fences, as in the photo)
    crest = wb * np.exp(-((s - sc) / 3.0) ** 2)
    tall = np.maximum(tall, CREST_TALL * T.smoothstep(CREST_TALL_AZ[0], CREST_TALL_AZ[1], az) * crest)
    bank = bank_face(x, y)
    bare = T.smoothstep(0.05, 0.38, T.fbm(x / 3.2, y / 9.0, 3, seed=303)) * T.smoothstep(0.62, 0.28, tall)
    bare = bare * (1.0 - (1.0 - BANK_BARE) * bank)    # the bank's face: near-continuous straw, little soil
    stalk = T.smoothstep(0.10, 0.45, T.fbm(x / 6.0, y / 14.0, 2, seed=305)) * (0.35 + 0.65 * tall)
    v = T.fbm(x / 5.0, y / 13.0, 3, seed=304) + 0.5 * T.fbm(x / 1.6, y / 4.0, 2, seed=306)
    warm = T.fbm(x / 9.0 + 7.0, y / 20.0, 2, seed=307)
    strip = (1.0 - wb) * (1.0 - T.smoothstep(T.BANK_TOE + 8.0, T.BANK_TOE + 16.0, s))   # left strip along the curb
    m = 0.50 * np.tanh(2.0 * v) * (1.0 + (STRIP_CONTRAST - 1.0) * strip)
    m = np.where(m < 0.0, m * (1.0 - BANK_DARK_LIFT * bank * wb), m)
    b = 1.0 + m - 0.14 * tall                                # tall stands carry more self-shadow
    dk = np.clip(1.0 - b, 0.0, None)                         # dark, weathered patches are browner
    tone = np.stack([b * (1 + 0.07 * warm), b * (1 - 0.10 * dk), b * (1 - 0.10 * warm - 0.25 * dk)], -1)
    # left of the bank the strip along the curb is a paler straw
    tone = tone * (1.0 + (np.array(STRIP_PALE) - 1.0) * strip[..., None])
    # shade: a multiplier applied after the 8-bit cap (build_scene.build_cover), so it darkens even
    # instances whose tint is capped
    shade = 1.0 - CREST_SHADE * wb * np.exp(-((s - sc) / CREST_SHADE_W) ** 2)
    return {'tall': tall, 'bare': bare, 'stalk': stalk, 'tone': tone, 'bank': bank, 'shade': shade, 'strip': strip,
            'low': low}


def bank_face(x, y):
    """0..1: how much the ground at (x, y) rises away from the camera (the bank's face)."""
    x = np.asarray(x, np.float64); y = np.asarray(y, np.float64)
    r = np.maximum(np.hypot(x, y), 1.0); ux, uy = x / r, y / r
    g = (T.height(x + 0.75 * ux, y + 0.75 * uy) - T.height(x - 0.75 * ux, y - 0.75 * uy)) / 1.5
    return T.smoothstep(0.015, 0.06, g)


def field_far_edge(x):
    """Far edge of the road (past curb + apron): the field starts here."""
    return T.road_center_y(x) + T.ROAD_HALF_WIDTH + 1.6


def field_y_max(x):
    """Top of the field: 1 m short of the first row's back fence where its downhill lots run, else
    140 m (and short of street 0's sidewalk)."""
    x = np.asarray(x, np.float64)
    st = streets()[0]
    ym = np.minimum(FIELD_Y_MAX + 4.0 * np.sin(x / 40.0), st.y(x) - 8.5)
    fenced = np.zeros(x.shape, bool)
    for x0, x1, _ in first_row_fence_runs():
        fenced |= (x >= x0) & (x <= x1)
    return np.where(fenced, first_row_back_y(x, st) - 1.0, ym)


def in_field(x, y):
    x = np.asarray(x, np.float64); y = np.asarray(y, np.float64)
    return (y > field_far_edge(x)) & (y < field_y_max(x)) & (np.abs(x) < FIELD_X_MAX)


# kind -> (base density /m2, thinning reference radius, thinning power, max r, visible height m).
# visible height: the point (x scale) that must be in view; for the grass, about half the card, so
# cards beyond the lip that would only peek over it (an even fringe: the hedge's straight top) are dropped
FIELD_KINDS = {
    'grass_patch':      (1.9, 18.0, 1.6, 150.0, 0.32),
    'grass_short':      (1.7, 18.0, 1.6, 150.0, 0.14),
    'dead_weed_stalks': (0.16, 30.0, 1.3, 150.0, 0.9),
    'thistle':          (0.05, 20.0, 1.5, 70.0, 0.45),
    'green_weed':       (0.03, 7.5, 1.7, 45.0, 0.2),
    'rock':             (0.01, 7.5, 1.7, 120.0, 0.08),
}


# seed: the roll picked (of 71-75, once each card's draws stopped depending on the visibility cull):
# in the hero view the tile-roofed house's small side windows clear and no street 0 through the hollow;
# in the photo-match view the dry field's colour and the left strip closest to the photo
def field_cover(kinds: dict, seed=72):
    """Ground cover of the dry field beyond the road (its own random stream: the lot's cover,
    scattered by ground_cover(), stays exactly as it was).

    Standing sward (grass_patch) and short, lodged grass (grass_short) split the field by the
    'tall' patch field; bare soil opens inside the short areas; dead stalks stand in clumps;
    patch heights follow 'tall' so the sward's top (and the field's skyline at its lip) is
    broken. Placements whose top the camera cannot see are skipped."""
    rng = np.random.default_rng(seed)
    out = []
    half = VIEW_HALF_ANGLE + 0.05                # nothing beyond the widest web view
    for kind, (dens, r0, pw, rmax, vis_h) in FIELD_KINDS.items():
        if kind not in kinds:
            continue
        nvar = int(kinds[kind].get('variants', 1))
        max_rot = math.radians(float(kinds[kind].get('max_rotation_deg', 180)))
        rmin = 40.0
        boost = BANK_BOOST if kind in ('grass_patch', 'grass_short') else 1.0
        n = int(dens * boost * 0.5 * (rmax ** 2 - rmin ** 2) * 2 * half)
        r = np.sqrt(rng.uniform(rmin ** 2, rmax ** 2, n))
        a = rng.uniform(-half, half, n)
        x, y = r * np.sin(a), r * np.cos(a)
        # beyond ~90 m a patch is ~15 px tall: thin a little faster there (the textured ground shows through)
        keep = np.minimum(1.0, (r0 / r) ** pw * np.minimum(1.0, 90.0 / r)) > rng.random(n)
        keep &= in_field(x, y)
        x, y = x[keep], y[keep]
        hab = field_habitat(x, y)
        tall, bare = hab['tall'], hab['bare']
        if kind == 'grass_patch':
            p = (1 - bare) * T.smoothstep(0.22, 0.48, tall)
            scale = (0.62 + 0.90 * tall) * rng.uniform(0.88, 1.12, len(x))
        elif kind == 'grass_short':
            p = (1 - 0.85 * bare) * T.smoothstep(0.62, 0.30, tall)
            scale = rng.uniform(0.85, 1.2, len(x)) * hab['low']
        elif kind == 'dead_weed_stalks':
            p = hab['stalk']
            scale = rng.uniform(0.8, 1.15, len(x))
        else:
            p = np.ones(len(x))
            scale = rng.uniform(0.8, 1.2, len(x))
        p = p * (1.0 + (boost - 1.0) * hab['bank']) / boost   # the extra density only on the bank's face
        keep = rng.random(len(x)) < p
        # every candidate's own draws (turn, variant, tint) are made before the visibility cull, so a
        # terrain edit that hides or reveals a few cards leaves every other card exactly as it was
        # (drawing them per kept card re-rolled the whole field after any change upstream)
        jit = rng.uniform(-max_rot, max_rot, len(x))
        var = rng.integers(0, nvar, len(x))
        tint = rng.uniform((0.88, 0.88, 0.85), (1.1, 1.06, 1.05), (len(x), 3))
        z = T.height(x, y)
        keep &= visible_top(x, y, z + vis_h * scale)
        # nothing just beyond the bank's crest: its tops would only fringe the crest and hide the fence
        s_, sc_, wb_ = T.bank_frame(x, y)
        keep &= ~((wb_ > 0.3) & (s_ > sc_ + 2.5))
        for i in np.where(keep)[0]:
            face = 0.0 if max_rot >= math.pi else -math.atan2(float(x[i]), float(y[i]))
            q = Placement('cover', (kind, int(var[i])), float(x[i]), float(y[i]), float(z[i]) - 0.01,
                          face + float(jit[i]), float(scale[i]),
                          tint=tuple(float(c) for c in tint[i] * hab['tone'][i]))
            q.extra['field'] = True
            q.extra['shade'] = float(hab['shade'][i])
            out.append(q)
    return out


# v5: no scrub in the strip in front of the photo's tile-roofed house (the photo shows a clean,
# narrow straw strip there), nor along the back fence in the hero view's centre
SCRUB_CLEAR = ((-0.30, -0.07, 125.0),)      # (azimuth from, to, up to y): kept open


def _scrub_ok(x, y):
    a = math.atan2(x, y)
    if abs(a) < 0.08 and y < 75:                  # keep the middle of the near field open
        return False
    if any(a0 < a < a1 and y < ym for a0, a1, ym in SCRUB_CLEAR):
        return False
    if abs(a) < 0.16 and y > float(field_y_max(x)) - 8.0:   # the hero view's fence line stays clear
        return False
    return True


def field_scrub(seed=53, clusters=7, singles=6):
    """Coyote brush on the bank: a few clumps of 2-4 dark shrubs, more of them toward the top of the
    field (where they break the skyline of the grass), a few singles, and three small ones low on
    the right bank's face (as in the photo). Hidden ones skipped. Waist to chest high: none
    reaches the top of a 1.8 m back fence."""
    rng = np.random.default_rng(seed)
    out = []
    centres = []
    tries = 0
    while len(centres) < clusters and tries < 5000:
        tries += 1
        x = float(rng.uniform(-190, 200)); y0 = float(field_far_edge(x)) + 6.0
        y = float(rng.uniform(y0, 125.0))
        if not in_view(x, y, 0.02) or not in_field(x, y) or not _scrub_ok(x, y):
            continue
        if not visible_top(x, y, float(T.height(x, y)) + (0.9 if len(centres) % 2 else 0.0)):
            continue                                       # every other clump on the open face of the field
        if any(math.hypot(x - cx, y - cy) < 18 for cx, cy in centres):
            continue
        centres.append((x, y))
    spots = [(cx, cy, int(rng.integers(2, 5))) for cx, cy in centres]
    for _ in range(singles * 8):
        if sum(1 for s in spots if s[2] == 1) >= singles:
            break
        x = float(rng.uniform(-170, 180)); y = float(rng.uniform(field_far_edge(x) + 4.0, 120.0))
        if in_view(x, y, 0.0) and in_field(x, y) and _scrub_ok(x, y):
            spots.append((x, y, 1))
    for a in (0.125, 0.145, 0.185):                       # photo: small dark shrubs low on the bank
        r = float(field_far_edge(a * 45.0)) / math.cos(a) + rng.uniform(3.0, 5.5)
        spots.append((r * math.sin(a), r * math.cos(a), -1))
    for cx, cy, k in spots:
        for j in range(max(k, 1)):
            x = cx + (rng.normal(0, 2.6) if k > 1 else 0.0)
            y = cy + (rng.normal(0, 1.5) if k > 1 else 0.0)
            sp = 'chaparral_shrub' if rng.random() < 0.85 else 'scrub_sapling'
            s = float(rng.uniform(0.55, 0.85)) if k > 0 else float(rng.uniform(0.42, 0.55))
            z = float(T.height(x, y))
            if not in_field(x, y) or not visible_top(x, y, z + 0.8 * s) or (k > 1 and not _scrub_ok(x, y)):
                continue
            p = _tree(sp, x, y, rng)
            p.scale = s
            dk = float(rng.uniform(0.80, 0.92))            # coyote brush: dark olive, darker than the straw
            p.tint = tuple(float(c) * dk * w for c, w in zip(p.tint, (0.96, 1.0, 0.92)))
            p.extra['field'] = True
            out.append(p)
    return out


def _tree(species, x, y, rng):
    d = math.hypot(x, y)
    p = Placement('tree', (species, None, lod_for(d, near=70.0, mid=160.0)), float(x), float(y),
                  float(T.height(x, y)) - 0.05, float(rng.uniform(0, 6.283)), float(rng.uniform(0.82, 1.18)),
                  tint=tuple(float(v) for v in (rng.uniform(0.85, 1.1), rng.uniform(0.88, 1.08), rng.uniform(0.85, 1.05))))
    # trees: structured colour families (same three draws, so the layout is unchanged);
    # the old independent jitter stays on the bark. Shrubs keep the old tint.
    import trees as TR   # lazy: trees needs bpy, the rest of this module does not
    t = p.tint
    leaf = TR.leaf_tint(species, (t[0] - 0.85) / 0.25, (t[1] - 0.88) / 0.20, (t[2] - 0.85) / 0.20)
    if leaf is not None:
        p.extra['bark_tint'] = t
        p.tint = leaf
    return p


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
