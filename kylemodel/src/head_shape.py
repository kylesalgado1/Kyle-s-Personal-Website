"""Analytic shape of Kyle's head (numpy only; millimetres; canonical head frame).

CANONICAL HEAD FRAME
--------------------
Origin = midpoint of the two corneal apices. x = Kyle's left (photo right), y = up,
z = forward (out of the face, toward the camera). The head is built symmetric in this
frame from photo-measured widths/heights and anthropometric depths (young East Asian
male); ``head.py`` then poses it (small yaw/roll measured in the photo) and warps it so
its landmarks project exactly onto the photo's.

The surface is star-shaped from the centre ``STAR`` and is the smooth union of three
solids, each given as an exit distance R along a ray from STAR:
* the skull vault (an ellipsoid, the scalp the hair grows from; see common.CRANIUM_*),
  masked out of the face region below the brow;
* the face block: everything behind the front surface ``front(x, y)`` (an elliptic
  shell that turns parallel to the view at the photo's face outline, plus nose, lips,
  chin, cheekbones, brow, eye sockets, and the lid spheres around the eyeballs),
  above the jaw underside ``jaw_y(x, z)``;
* the neck, an elliptic cylinder through common.NECK_TOP / NECK_BASE.

Units: mm. All functions are vectorised over numpy arrays.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


# ----------------------------------------------------------------------------- helpers
def cr_interp(x, xs, ys):
    """Catmull-Rom interpolation through (xs ascending, ys); clamps outside."""
    xs = np.asarray(xs, float)
    ys = np.asarray(ys, float)
    x = np.clip(np.asarray(x, float), xs[0], xs[-1])
    i = np.clip(np.searchsorted(xs, x) - 1, 0, len(xs) - 2)
    x0, x1 = xs[i], xs[i + 1]
    t = (x - x0) / np.maximum(x1 - x0, 1e-9)
    y0, y1 = ys[i], ys[i + 1]
    ym = ys[np.maximum(i - 1, 0)]
    yp = ys[np.minimum(i + 2, len(xs) - 1)]
    xm = xs[np.maximum(i - 1, 0)]
    xp = xs[np.minimum(i + 2, len(xs) - 1)]
    m0 = np.where(i > 0, (y1 - ym) / np.maximum(x1 - xm, 1e-9), (y1 - y0) / np.maximum(x1 - x0, 1e-9)) * (x1 - x0)
    m1 = np.where(i + 2 < len(xs), (yp - y0) / np.maximum(xp - x0, 1e-9), (y1 - y0) / np.maximum(x1 - x0, 1e-9)) * (x1 - x0)
    t2, t3 = t * t, t * t * t
    return (2 * t3 - 3 * t2 + 1) * y0 + (t3 - 2 * t2 + t) * m0 + (-2 * t3 + 3 * t2) * y1 + (t3 - t2) * m1


def smax(a, b, k):
    """Polynomial smooth maximum (blend width k, scalar or array)."""
    k = np.maximum(np.asarray(k, float), 1e-6)
    h = np.clip(0.5 + 0.5 * (a - b) / k, 0.0, 1.0)
    return b + (a - b) * h + k * h * (1.0 - h)


def smin(a, b, k):
    return -smax(-a, -b, k)


def bump(x, y, cx, cy, rx, ry, h, p=2.0):
    """Compact smooth bump: h * (1 - d^2)^p for d < 1 (d = elliptic distance)."""
    d2 = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2
    return h * np.clip(1.0 - d2, 0.0, None) ** p


def gauss(x, y, cx, cy, rx, ry, h):
    return h * np.exp(-(((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2))


def smoothstep_(e0, e1, x):
    t = np.clip((np.asarray(x, float) - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


NECK_BULGE_TAPER_SCALE = 2.1    # the neck bulge's taper, relative to HeadParams.neck_bulge's (see neck_bulge_offset)


def polyline_distance(px, py, pts):
    """Distance from points (px, py) to a 2D polyline (M, 2); also the parameter along it (0..1)."""
    pts = np.asarray(pts, float)
    best = np.full(np.shape(px), np.inf)
    par = np.zeros(np.shape(px))
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    total = cum[-1]
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        ab = b - a
        L2 = max(ab @ ab, 1e-12)
        t = np.clip(((px - a[0]) * ab[0] + (py - a[1]) * ab[1]) / L2, 0, 1)
        dx = px - (a[0] + t * ab[0])
        dy = py - (a[1] + t * ab[1])
        d = np.sqrt(dx * dx + dy * dy)
        m = d < best
        best = np.where(m, d, best)
        par = np.where(m, (cum[i] + t * seg[i]) / total, par)
    return best, par


# ----------------------------------------------------------------------------- the mouth, a little slimmer
# Round 4 (the user: "lips a little less thick"): the mouth is the traced one (HeadParams' canonical lines, the photo's
# landmarks) with each vermilion border moved toward the lip line by LIP_THIN of its height at the midline, tapering
# to 0 at the corners; the lip line, the corners, the mouth's width, the philtrum and the chin stay. ONE map,
# MouthThinning, gives that mouth everywhere: the head's relief (Head.muzzle: the lips' relief at a point is the traced
# mouth's at source_y), the fit's vermilion targets and correspondences (head.HeadBuilder.fit_to_photo: .upper /
# .lower) and the skin texture (face_texture.lip_thin_uv: the photo's mouth warped the same way, so the thinned
# vermilion shows the traced one and the skin band just outside each border stretches to fill, then identity).
# The lips also project less (Head.lip_profile).
LIP_THIN = (0.13, 0.13)          # share of the upper / lower vermilion height removed at the midline (0 at the corners)
LIP_THIN_BAND_MM = (7.0, 8.0)    # skin above the upper / below the lower border that stretches to fill (mm; the photo's
                                 # philtrum points and mentolabial sulcus stay outside the bands)
LIP_THIN_EASE = 0.2              # share of a band over which its stretch eases in and out (C1; uniform in between)
LIP_BULGE_KEEP = (0.68, 0.80)    # share of the upper / lower lip's forward projection kept (beyond the philtrum-sulcus
                                 # line; blended across the stomion) and of its vermilion border ridge
LIP_SKIN_LINE = (-50.0, -86.6)   # canonical y of that line's ends: the philtrum and the mentolabial sulcus (muz_y)


class MouthThinning:
    """The traced mouth a little slimmer, in a 2D frame where the mouth runs along x: lip_line, upper and lower
    (vermilion borders) are polylines sorted by x from corner to corner, sharing the corner points; up = +1 where the
    upper lip has the larger y (canonical mm), -1 where it has the smaller (photo px); band = the (upper, lower) skin
    band widths in the same units.

    At x, each border moves toward the lip line by D(x) = thin * (1 - r^2) * h(x) (h its height above / below the lip
    line, r = 0 at the mouth's centre and 1 at the corners). upper / lower: the thinned borders (the traced vertices
    moved so). source_y(x, y): the y of the traced mouth that a point (x, y) of the thinned one shows: between the lip
    line and a thinned border the traced vermilion stretched linearly onto it; over the band beyond, the skin it
    displaced, the displacement easing to 0 (C1 throughout; identity past the bands, on the lip line and outside the
    corners)."""

    def __init__(self, lip_line, upper, lower, up, band, thin=LIP_THIN, ease=LIP_THIN_EASE, n=2048):
        ll = np.asarray(lip_line, float)
        self.up = float(up)
        self.band = tuple(float(b) for b in band)
        self.ease = float(ease)
        self.xc, self.hw = 0.5 * (ll[0, 0] + ll[-1, 0]), 0.5 * (ll[-1, 0] - ll[0, 0])
        self.gx = np.linspace(ll[0, 0], ll[-1, 0], n)
        self.gyl = cr_interp(self.gx, ll[:, 0], ll[:, 1])
        self.gh, self.gD, thinned = [], [], []
        for line, sgn, f0 in ((upper, 1.0, thin[0]), (lower, -1.0, thin[1])):
            line = np.asarray(line, float)
            h = np.maximum((cr_interp(self.gx, line[:, 0], line[:, 1]) - self.gyl) * self.up * sgn, 0.0)
            self.gh.append(h)
            self.gD.append(self.frac(self.gx, f0) * h)
            # the traced vertices moved toward the lip line by D at their own x (exact there)
            hk = np.maximum((line[:, 1] - cr_interp(line[:, 0], ll[:, 0], ll[:, 1])) * self.up * sgn, 0.0)
            out = line.copy()
            out[:, 1] = line[:, 1] - self.up * sgn * self.frac(line[:, 0], f0) * hk
            thinned.append(out)
        self.upper, self.lower = thinned

    def frac(self, x, f0):
        """Share of the vermilion height removed at x: f0 at the mouth's centre, 0 at and beyond the corners."""
        r = (np.asarray(x, float) - self.xc) / self.hw
        return f0 * np.clip(1.0 - r * r, 0.0, 1.0)

    def _ease_out(self, tau, m):
        """Displacement over a band (1 at its inner edge, 0 at its outer edge) as a function of tau in [0, 1]: its
        slope starts at +m (matching the stretched vermilion's), eases to a constant over the first LIP_THIN_EASE of
        the band and back to 0 over the last (C1), so the skin stretches about uniformly in between."""
        a = b = self.ease
        c = (1.0 + m * a / 2.0) / (1.0 - (a + b) / 2.0)
        g_a = 1.0 + (m - c) * a / 2.0
        g_b = g_a - c * (1.0 - a - b)
        u = tau - (1.0 - b)
        return np.where(tau <= a, 1.0 + m * tau - (m + c) * tau * tau / (2.0 * a),
                        np.where(tau <= 1.0 - b, g_a - c * (tau - a), g_b - c * u + c * u * u / (2.0 * b)))

    def source_y(self, x, y):
        """y of the traced mouth shown at (x, y) of the thinned one (arrays, broadcast)."""
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        xi = np.clip(x, self.gx[0], self.gx[-1])
        t = (y - np.interp(xi, self.gx, self.gyl)) * self.up        # > 0 toward the upper border
        shift = np.zeros(x.shape)
        for k, sgn in ((0, 1.0), (1, -1.0)):
            D = np.interp(xi, self.gx, self.gD[k])
            hp = np.interp(xi, self.gx, self.gh[k]) - D                 # thinned height
            B = self.band[k]
            s = t * sgn                                                 # distance into this lip / beyond its border
            act = (s > 0.0) & (s < hp + B) & (np.abs(D) > 1e-12)
            if not act.any():
                continue
            s, Da, hpa = s[act], D[act], np.maximum(hp[act], 1e-9)
            # (D < 0 widens instead, EyeOpening: the traced content stretches onto the wider opening and the band
            # beyond compresses; the same formulas, monotone in y for either sign)
            tau = (s - hpa) / B
            disp = np.where(s <= hpa, s * Da / hpa, Da * self._ease_out(np.clip(tau, 0.0, 1.0), B / hpa))
            shift[act] = sgn * disp
        return y + self.up * shift


def photo_mouth_thinning(Lm):
    """MouthThinning of the photo's traced mouth (landmarks 'mouth', photo px; the upper lip has the smaller y), its
    bands scaled from mm by the mouth's width (corner to corner: px per mm of HeadParams' width)."""
    m = Lm['mouth']
    ll = np.asarray(m['lip_line'], float)
    px_per_mm = (ll[-1, 0] - ll[0, 0]) / (2.0 * HeadParams().mouth_corner_x)
    return MouthThinning(ll, m['upper_vermilion'], m['lower_vermilion'], up=-1.0,
                         band=tuple(b * px_per_mm for b in LIP_THIN_BAND_MM))


# ----------------------------------------------------------------------------- the eyes, a little bigger
# Round 5 (the user, 2026-11-29: "make my eyes a little bigger", with a second photo of them for reference): each eye
# opens a little wider than the traced one. Its upper lid rises by EYE_OPEN[eye][0] of its height above the canthal line
# at the middle of the eye and its lower lid drops by EYE_OPEN[eye][1] of its depth below it, both tapering to 0 at the canthi
# (MouthThinning's profile), so the corners, the eye's width and the canthal angles stay; most of it goes to the upper
# lid (the iris's lower edge already meets the lower lid: dropping it would bare sclera under the iris). ONE map per
# eye, EyeOpening (MouthThinning with negative thinning: the lids move away from the canthal line), gives that opening
# everywhere: the head's eye openings, pretarsal bands and crease rows (head.HeadBuilder reads opened_eyes()) and the
# skin texture (face_texture.feature_uv: the photo's eye warped the same way, so the opened lid shows the traced one with
# its lash line and the skin band beyond it (the pretarsal skin and the crease above the upper lid) compresses to make
# room, then identity). The iris, the eyeball, the canthi and the catchlights stay the photo's; reference/landmarks.json
# stays the photo's measurement.
# per eye: share of the upper lid's height / lower lid's depth (from the canthal line) added at the middle of the eye
# (0 at the canthi). Round 5 used R (0.21, 0.04), L (0.27, 0.04) (Kyle's left lid covers more of its iris in the photo,
# 4.9 px vs 3.6). Round 6 (the user, later on 2026-11-29, with a crop of the reference photo's own eyes: "make the eyes
# be like the screenshot, like slightly revert back to the eyes before"): the photo's opening again, 0 for both eyes
# (EyeOpening is then the identity; the machinery stays). With the round-6 lashes the visible opening matches the
# photo's (build/verify/r6/tools/aperture.py: mean open rows R 6.9 / L 7.0 vs 6.8 / 6.6; round 5 9.5 / 9.6)
EYE_OPEN = {'eye_R': (0.0, 0.0), 'eye_L': (0.0, 0.0)}
EYE_OPEN_BAND_PX = (12.0, 8.0)   # photo px (~6 / 4 mm at the eyes) of skin above the upper / below the lower lid that
                                 # compresses to make room (the crease, 5.5-7.5 px above the lid, moves ~half as far)
EYE_OPEN_EASE = 0.3              # share of a band over which its compression eases in and out (C1)


class EyeOpening(MouthThinning):
    """One eye's opening a little wider than the traced one (photo px; see EYE_OPEN): MouthThinning about the canthal
    line with the lids moved away from it. upper / lower: the opened lids (traced vertices moved, sorted by x, the
    canthi shared); source_y(x, y): the traced eye's y that a point of the opened one shows; derived_y(x, y): its
    inverse (where a traced point lies in the opened eye)."""

    def __init__(self, eye, opening=EYE_OPEN['eye_R'], band=EYE_OPEN_BAND_PX, ease=EYE_OPEN_EASE):
        up = np.asarray(eye['upper'], float)
        lo = np.asarray(eye['lower'], float)
        up, lo = up[np.argsort(up[:, 0])], lo[np.argsort(lo[:, 0])]
        a, b = up[0], up[-1]
        line = np.stack([a, 0.5 * (a + b), b])                      # the canthal line (straight, canthus to canthus)
        super().__init__(line, up, lo, up=-1.0, band=band, thin=(-opening[0], -opening[1]), ease=ease)

    def derived_y(self, x, y, iters=40):
        """Inverse of source_y in y (bisection; source_y is monotone in y at fixed x)."""
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        reach = float(max(np.max(np.abs(g)) for g in self.gD)) + 1.0
        lo, hi = y - reach, y + reach
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            below = self.source_y(x, mid) < y
            lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
        return 0.5 * (lo + hi)


def photo_eye_openings(Lm):
    """{'eye_R': EyeOpening, 'eye_L': EyeOpening} of the photo's traced eyes (landmarks, photo px)."""
    return {e: EyeOpening(Lm[e], EYE_OPEN[e]) for e in ('eye_R', 'eye_L')}


def eye_open_source(uv, Lm, ops=None):
    """Photo positions (N, 2) of the opened eyes -> the traced photo positions they show (identity away from the eyes;
    x is kept)."""
    ops = ops or photo_eye_openings(Lm)
    out = np.array(uv, float, copy=True)
    for op in ops.values():
        out[:, 1] = op.source_y(out[:, 0], out[:, 1])
    return out


def opened_eyes(Lm):
    """A copy of the landmarks with each eye opened (EyeOpening): 'upper' / 'lower' the opened lids (in the traced
    order, lateral -> medial) and 'crease' moved where the opening's band takes it. The canthi, the iris (centre,
    radius) and the catchlight stay the photo's. The head's geometry reads this; photo-space measurements (the crease's
    dark line, the iris albedo, the skin texture's lookups) keep the traced landmarks."""
    import copy
    out = copy.deepcopy(Lm)
    for e, op in photo_eye_openings(Lm).items():
        d = out[e]
        for k, pts in (('upper', op.upper), ('lower', op.lower)):
            ref = np.asarray(Lm[e][k], float)
            d[k] = (pts if ref[0, 0] <= ref[-1, 0] else pts[::-1]).tolist()
        cr = np.asarray(Lm[e]['crease'], float)
        d['crease'] = np.stack([cr[:, 0], op.derived_y(cr[:, 0], cr[:, 1])], -1).tolist()
        d['opening_px'] = {'upper_rise': float(-np.min(op.gD[0])), 'lower_drop': float(-np.min(op.gD[1]))}
    return out


# ----------------------------------------------------------------------------- parameters
@dataclass
class HeadParams:
    """All numbers in mm, canonical head frame. Defaults: Kyle, measured on the photo
    (x/y) and anthropometric (depths). head.py overrides the photo-measured ones."""
    # eyes (centres of the eyeballs) and lids
    eye_x: float = 31.0
    eye_y: float = 0.0
    eye_z: float = -13.0
    eyeball_r: float = 12.0
    eye_L: tuple | None = None     # per-side eyeball centres (x, y, z); default (+-eye_x, eye_y, eye_z)
    eye_R: tuple | None = None
    lid_r: float = 13.5           # lid skin sphere around the eyeball centre (0.5 mm over the cornea apex)
    lid_k: float = 1.6            # smooth-max blend of lids into the face
    # face outline half-width W(y) (metric, at the silhouette) and silhouette depth zs(y)
    out_y: tuple = (60, 40, 20, 0, -17, -27, -37, -57, -77, -90, -97.7, -105, -110, -114, -116.5)
    out_w: tuple = (40, 48, 57, 66.5, 68.8, 71.5, 72.5, 71.5, 67.0, 62.0, 57.0, 47.5, 37.5, 23.0, 4.0)
    out_zs: tuple = (-36, -40, -42, -46, -48, -50, -52, -56, -60, -62, -60, -48, -32, -20, -13)
    # base shell midline depth zb(y) and flatness exponent
    mid_y: tuple = (60, 40, 20, 10, 0, -10, -20, -30, -45, -55, -67, -80, -90, -100, -108, -113, -116.5)
    mid_z: tuple = (5, 7, 9.8, 7, 2.5, 2.0, 2.0, 3.0, 5.0, 6.0, 5.0, 4.0, 2.0, 4.0, 1.0, -4.0, -12.0)
    shell_p: float = 2.35
    # nose (midline ridge): height above the shell h(y), half-width w(y)
    nose_y: tuple = (12, 5, -3, -12, -20, -26, -29.5, -33, -37, -41, -44, -47.5)
    nose_h: tuple = (0.0, 3.5, 6.5, 10.5, 15.5, 21.0, 23.5, 21.5, 15.0, 8.0, 3.5, 0.0)
    nose_w: tuple = (6.0, 7.0, 8.0, 9.5, 11.5, 13.0, 13.5, 14.0, 12.5, 10.5, 9.0, 8.0)
    nose_x: float = 0.0
    alar_x: float = 15.0
    alar_y: float = -37.5
    alar_r: tuple = (8.0, 7.0)
    alar_h: float = 4.2
    nostril_x: float = 10.0
    nostril_y: float = -38.5
    nostril_r: tuple = (4.0, 2.4)
    nostril_d: float = 1.8
    # mouth / chin midline profile (target depth) and lateral extent
    muz_y: tuple = (-43.4, -50, -55, -58.5, -62, -65.5, -67.1, -69, -73, -77, -79.5, -83, -86.6, -92, -100, -107, -112, -116.5)
    muz_z: tuple = (12.0, 12.6, 13.3, 13.8, 13.1, 11.5, 10.3, 11.0, 12.0, 12.0, 10.6, 7.3, 5.0, 5.6, 8.0, 5.0, 0.0, -11.0)
    muz_w: tuple = (24, 30, 34, 36, 37, 37, 37, 36, 35, 33, 31, 29, 27, 27, 26, 23, 17, 9)
    mouth_corner_x: float = 25.0
    mouth_corner_y: float = -68.3
    lip_line: list = field(default_factory=lambda: [[-25, -68.3], [-17, -68.6], [-9, -67.6], [-3, -66.9], [0, -67.1], [3, -66.9], [9, -67.6], [17, -68.6], [25, -68.3]])
    upper_vermilion: list = field(default_factory=lambda: [[-25, -68.3], [-19.5, -63.7], [-14, -60.1], [-7.6, -57.6], [0, -59.0], [7.6, -57.6], [14, -60.1], [19.5, -63.7], [25, -68.3]])
    lower_vermilion: list = field(default_factory=lambda: [[-25, -68.3], [-20.6, -71.8], [-14.6, -75.8], [-7.6, -78.3], [0, -79.3], [7.6, -78.3], [14.6, -75.8], [20.6, -71.8], [25, -68.3]])
    # cheek / brow / orbit shaping
    malar: tuple = (40.0, -22.0, 20.0, 14.0, 5.0)        # x, y, rx, ry, h
    brow: tuple = (26.0, 16.5, 18.0, 6.5, 3.0)
    orbit: tuple = (16.0, 10.0, 3.0)                       # rx, ry, depth (centred on the eye)
    medial: tuple = (16.5, -1.5, 5.0, 6.0, 5.0)            # x, y, rx, ry, depth
    tear: tuple = (28.0, -12.0, 12.0, 4.0, 1.0)            # tear-trough hollow
    nasolabial: float = 0.8
    # jaw underside: border curve (x, y, z) from the menton back to the gonion, and the midline sag
    # (follows the front-view jaw outline (W(y), y, zs(y)) from the chin, then turns up at the gonion)
    jaw_border: tuple = ((4.0, -116.5, -13.0), (23.0, -114.0, -20.0), (37.5, -110.0, -32.0), (47.5, -105.0, -46.0),
                         (56.0, -98.0, -58.0), (59.5, -91.0, -66.0), (57.0, -101.0, -76.0), (50.0, -126.0, -92.0))
    jaw_mid_y: float = -119.0
    jaw_side_k: float = 0.0
    k_jaw: float = 7.0             # (4 mm: the chin's and the jaw's underside edge read as a crease from below)
    # the submental sag meets the flat beside the border with a smooth minimum this wide (mm): its slope there
    # (~27 deg) left a crease along the border under the jaw, seen from the side and below
    jaw_border_k: float = 5.0
    # the face-neck blend under the jaw (mm; rays pointing down and forward from the star centre): 14 mm left the
    # junction a ~5 mm radius crease from the side and below while it sat right behind the chin; 26 mm then
    # filled the whole chin-neck angle with one convex curve (a double chin in profile, user 2026-12-04). With the
    # neck set back (neck_top, round 13) the junction is the cervical angle ~45 mm behind the menton, where a
    # tighter, still rounded corner is what the profile photos show
    k_jaw_neck: float = 12.0
    face_back_z: float = -150.0
    face_top_y: float = 30.0
    face_top_drop: float = 14.0
    # the face block is bounded behind by this ellipsoid (keeps it inside vault + neck)
    face_bound_c: tuple = (0.0, -32.0, -62.0)
    face_bound_a: tuple = (82.0, 100.0, 92.0)
    # skull vault (ellipsoid), relative to the canonical origin
    vault_c: tuple = (0.0, 20.0, -86.0)
    vault_a: tuple = (78.0, 80.0, 96.0)
    # neck (two ellipses, centre (x, y, z) + semi-axes (ax, az)), extended down to neck_bottom
    neck_top: tuple = (1.0, -125.0, -82.0, 64.0, 55.0)
    neck_base: tuple = (-2.0, -193.0, -100.0, 66.0, 58.0)
    neck_bottom: float = -265.0
    # Round 13 (2026-12-04, the user's profile photos reference/user-photos/kyle-profile-*-2026-12-04.jpg): the
    # throat sat right under the ear line (front z -27, 31 mm behind the pogonion), so in profile the chin ran
    # straight into the neck - a double chin. The right-profile photo (scaled by subnasale-menton) has a level
    # submental plane at y ~-118 from the menton back to the cervical point at z ~-57, and the throat at z -57..-63
    # down to y -135; the left one (chin raised) agrees (~50 mm menton -> cervical point). The FRONT half of the
    # neck's section (in front of its centre) gets a semi-axis smaller by D: (D mm, full below y_hi, 0 above y_hi0
    # (behind the jaw angle, under the ears); the throat keeps the full D down to y_lo, below which it comes forward
    # again to the neck's own front at y_lo0 (the tee collar keeps its neck)).
    # The radial solid recedes by D all the way down: a throat that comes forward below the cervical point is hidden
    # from the star centre by the receded part above it (rays grazed or left the neck early: rings dropped, 100 mm
    # triangles bridged the throat). head.py moves the vertices below y_lo forward instead (neck_front_restore, like
    # neck_bulge_offset), on the star-visible mesh. The ellipses stay: the sides (the photo's outline,
    # fit_neck_outline), the nape and what hoodie.py fits to common.NECK_* do not move.
    neck_front_recede: tuple = (32.0, -105.0, -92.0, -135.0, -200.0)
    # ... over the front of the throat only: the full D within the first cosine of the forward direction (r_z / |r_xz|
    # from the neck's axis), none beyond the second. Receding the whole front half moved the neck beside the jaw angle,
    # where the photo camera sees past it onto the inner side of the hair curtain behind Kyle's left ear: those texels
    # took the photo's skin matte (holes, patched by black cover faces: shards in the side views). The profile (the
    # midline) keeps the full recession; with these the midline stays the most forward point (the profile's outline:
    # 0.35..0.80 left the throat ~8 mm further forward at 55-60 deg than the midline), 0.5 mm less at 75 deg, none at 85.
    neck_front_spread: tuple = (0.15, 0.60)
    # the photo's neck is ~5 mm a side wider than the ellipses where it shows between the hood rim and the tee
    # collar (photo rows 940-965 on Kyle's right, 965-1000 on his left; canonical y ~-138..-172):
    # (extra half-width mm, centre y on the -x side, centre y on the +x side, flat half-length, taper length)
    neck_bulge: tuple = (5.5, -150.0, -164.0, 12.0, 14.0)
    # star centre and blends
    star: tuple = (0.0, -18.0, -82.0)
    k_face_vault: float = 14.0
    k_face_neck: float = 14.0
    k_vault_neck: float = 18.0


# ----------------------------------------------------------------------------- front surface
class Head:
    def __init__(self, P: HeadParams | None = None):
        self.P = P or HeadParams()

    def eye_center(self, side):
        """side: +1 = Kyle's left (+x), -1 = right."""
        P = self.P
        c = P.eye_L if side > 0 else P.eye_R
        if c is None:
            return np.array([side * P.eye_x, P.eye_y, P.eye_z])
        return np.asarray(c, float)

    # -- base shell
    def outline(self, y):
        P = self.P
        oy = np.array(P.out_y)[::-1]
        return cr_interp(y, oy, np.array(P.out_w)[::-1]), cr_interp(y, oy, np.array(P.out_zs)[::-1])

    def midline(self, y):
        P = self.P
        my = np.array(P.mid_y)[::-1]
        return cr_interp(y, my, np.array(P.mid_z)[::-1])

    def base(self, x, y):
        W, zs = self.outline(y)
        zb = self.midline(y)
        t = np.abs(x) / np.maximum(W, 1e-3)
        inner = zs + (zb - zs) * np.sqrt(np.clip(1.0 - np.clip(t, 0, 1) ** self.P.shell_p, 0.0, 1.0))
        outer = zs - 6.0 * (np.abs(x) - W)                 # steep wall beyond the outline
        return np.where(t <= 1.0, inner, outer)

    # -- features
    def nose(self, x, y):
        P = self.P
        ny = np.array(P.nose_y)[::-1]
        h = cr_interp(y, ny, np.array(P.nose_h)[::-1])
        w = cr_interp(y, ny, np.array(P.nose_w)[::-1])
        inside = (y <= P.nose_y[0]) & (y >= P.nose_y[-1])
        t = np.abs(x - P.nose_x) / np.maximum(w, 1e-3)
        # sharper bridge, rounder tip: exponent goes 1.5 -> 2 down the nose
        e = cr_interp(y, np.array([-47.5, -26, -12, 12]), np.array([2.0, 2.0, 1.6, 1.5]))
        prof = np.clip(1.0 - np.clip(t, 0, 1) ** e, 0, 1) ** 2.0
        n = np.where(inside, h * prof, 0.0)
        # alae + nostrils
        for s in (-1.0, 1.0):
            n = n + bump(x, y, s * P.alar_x, P.alar_y, P.alar_r[0], P.alar_r[1], P.alar_h, 1.5)
            # alar crease: a groove ring just outside the wing
            dx = (x - s * P.alar_x) / (P.alar_r[0] * 1.08)
            dy = (y - P.alar_y) / (P.alar_r[1] * 1.08)
            ring = np.sqrt(dx * dx + dy * dy)
            lower_lat = (y < P.alar_y + 3.0) | (np.abs(x) > P.alar_x)
            n = n - 0.8 * np.exp(-((ring - 1.0) / 0.10) ** 2) * lower_lat
            n = n - bump(x, y, s * P.nostril_x, P.nostril_y, P.nostril_r[0], P.nostril_r[1], P.nostril_d, 1.5)
        return n

    def mouth_thin(self):
        """The slimmer mouth in this frame (MouthThinning of HeadParams' traced lines; canonical mm)."""
        th = getattr(self, '_mouth_thin', None)
        if th is None:
            P = self.P
            th = self._mouth_thin = MouthThinning(P.lip_line, P.upper_vermilion, P.lower_vermilion, up=1.0,
                                                  band=LIP_THIN_BAND_MM)
        return th

    def lip_profile(self, ys):
        """Midline target depth (muz_z) of the traced mouth at heights ys, with the lips' forward projection beyond the
        line from the philtrum to the mentolabial sulcus (LIP_SKIN_LINE) reduced to LIP_BULGE_KEEP (upper lip above the
        stomion, muz_y[6], lower lip below); unchanged outside that span (the philtrum above, the sulcus and chin
        below)."""
        P = self.P
        my, mz = np.array(P.muz_y)[::-1], np.array(P.muz_z)[::-1]
        z = cr_interp(ys, my, mz)
        ya, yb = LIP_SKIN_LINE
        za, zb = cr_interp(np.array([ya, yb]), my, mz)
        base = za + (ys - ya) * (zb - za) / (yb - ya)
        win = smoothstep_(ya, ya - 5.0, ys) * smoothstep_(yb, yb + 3.6, ys)
        ku, kl = LIP_BULGE_KEEP
        keep = kl + (ku - kl) * smoothstep_(P.muz_y[6] - 2.0, P.muz_y[6] + 2.0, ys)     # (upper lip above the stomion)
        return z - (1.0 - keep) * win * (z - base)

    def muzzle(self, x, y):
        """Lips and chin: (target midline depth - shell midline) spread laterally. The mouth is the traced one a little
        slimmer and less full (round 4): its relief at (x, y) is the traced mouth's at mouth_thin().source_y(x, y)
        with the lips' projection reduced (lip_profile), and the vermilion ridges follow the thinned borders."""
        P = self.P
        th = self.mouth_thin()
        my = np.array(P.muz_y)[::-1]
        target = self.lip_profile(th.source_y(x, y))
        w = cr_interp(y, my, np.array(P.muz_w)[::-1])
        lift = target - self.midline(y)
        # philtrum region blends with the nose base above the subnasale
        top = np.clip((P.muz_y[0] + 4.0 - y) / 9.0, 0, 1)
        top = top * top * (3 - 2 * top)
        on = (y <= P.muz_y[0] + 4.0) & (y >= P.muz_y[-1])
        t = np.clip(np.abs(x) / np.maximum(w, 1e-3), 0, 1)
        m = lift * (1.0 - t * t) ** 1.25
        m = np.where(on, m * top, 0.0)
        # lip line groove (stomion), deeper toward the corners; vermilion border ridges
        d, par = polyline_distance(x, y, P.lip_line)
        corner = np.abs(par - 0.5) * 2.0
        m = m - (1.4 + 1.2 * corner ** 2) * np.exp(-(d / 0.75) ** 2)
        for line, hgt in ((th.upper, 0.45 * LIP_BULGE_KEEP[0]), (th.lower, 0.25 * LIP_BULGE_KEEP[1])):
            d2, par2 = polyline_distance(x, y, line)
            fade = np.clip(1.0 - (np.abs(par2 - 0.5) * 2.0) ** 4, 0, 1)
            m = m + hgt * fade * np.exp(-(d2 / 0.9) ** 2)
        # mouth corners (commissure dimples) and the philtrum groove
        for s in (-1.0, 1.0):
            m = m - gauss(x, y, s * P.mouth_corner_x, P.mouth_corner_y, 3.0, 2.2, 2.2)
        m = m - gauss(x, y, 0.0, -51.0, 2.4, 5.5, 0.9) * (y < -44.0)
        for s in (-1.0, 1.0):
            m = m + gauss(x, y, s * 4.2, -51.0, 1.6, 5.5, 0.35) * (y < -44.0)
        return m

    def cheeks(self, x, y):
        P = self.P
        out = np.zeros(np.broadcast(x, y).shape)
        for s in (-1.0, 1.0):
            mx, my_, mrx, mry, mh = P.malar
            out = out + gauss(x, y, s * mx, my_, mrx, mry, mh)
            bx, by, brx, bry, bh = P.brow
            out = out + gauss(x, y, s * bx, by, brx, bry, bh)
            orx, ory, od = P.orbit
            ec = self.eye_center(s)
            out = out - gauss(x, y, ec[0], ec[1], orx, ory, od)
            mdx, mdy, mdrx, mdry, mdd = P.medial
            out = out - gauss(x, y, s * mdx, mdy, mdrx, mdry, mdd)
            tx, ty, trx, tryy, td = P.tear
            out = out - gauss(x, y, s * tx, ty, trx, tryy, td)
            # nasolabial fold: groove from the alar base toward the mouth corner, ridge on the cheek side
            a = np.array([s * (P.alar_x + 3.0), P.alar_y - 6.0])
            b = np.array([s * (P.mouth_corner_x + 6.0), P.mouth_corner_y + 1.0])
            d, par = polyline_distance(x, y, [a, b])
            fade = np.sin(np.clip(par, 0, 1) * np.pi) ** 0.7
            side = np.sign((x - a[0]) * (b[1] - a[1]) - (y - a[1]) * (b[0] - a[0])) * s
            out = out - P.nasolabial * fade * np.exp(-(d / 1.3) ** 2)
            out = out + 0.6 * P.nasolabial * fade * np.exp(-((d - 2.6) / 2.0) ** 2) * (side < 0)
        return out

    def lid(self, x, y):
        """Lid skin sphere around each eyeball (front hemisphere), -inf outside its disc."""
        P = self.P
        out = np.full(np.broadcast(x, y).shape, -1e9)
        for s in (-1.0, 1.0):
            ec = self.eye_center(s)
            r2 = (x - ec[0]) ** 2 + (y - ec[1]) ** 2
            z = ec[2] + np.sqrt(np.clip(P.lid_r ** 2 - r2, 0, None))
            # outside the disc the sphere's side is vertical: fall away steeply
            z = np.where(r2 < P.lid_r ** 2, z, ec[2] - 8.0 * (np.sqrt(r2) - P.lid_r))
            out = np.maximum(out, z)
        return out

    def front(self, x, y, with_lids=True):
        z = self.base(x, y) + self.nose(x, y) + self.muzzle(x, y) + self.cheeks(x, y)
        # above the brow the face sinks behind the vault (the forehead is the vault's)
        t = np.clip((y - 20.0) / 14.0, 0, 1)
        z = z - 14.0 * t * t * (3 - 2 * t)
        if with_lids:
            z = smax(z, self.lid(x, y), self.P.lid_k)
        return z

    # -- jaw underside
    def jaw_y(self, x, z):
        """Height of the jaw's underside at (x, z): the mandible border curve, with the soft
        submental surface sagging between the two borders (y >= this is inside the face block)."""
        P = self.P
        jb = np.array(P.jaw_border)
        zs = jb[::-1, 2]
        bx = cr_interp(z, zs, jb[::-1, 0])          # border half-width at this depth
        by = cr_interp(z, zs, jb[::-1, 1])          # border height at this depth
        mid = np.minimum(P.jaw_mid_y, by)
        te = np.abs(x) / np.maximum(bx, 1e-3)
        sag = mid + (by - mid) * np.minimum(te, 1.0) ** 2
        # lateral to the border the side of the jaw/cheek rises (masseter flank, ~32 deg off vertical)
        flank = by + P.jaw_side_k * np.maximum(np.abs(x) - bx, 0.0)
        if P.jaw_border_k > 0:
            # (the sag runs on past the border and meets the flank in a smooth minimum: no crease along the border)
            y_under = smin(mid + (by - mid) * te ** 2, flank, P.jaw_border_k)
        else:
            y_under = np.where(np.abs(x) > bx, flank, sag)
        # in front of the menton's depth the front surface alone closes the chin
        return np.where(z > jb[0, 2], -1e9, y_under)


# ----------------------------------------------------------------------------- radial union
def _ray_ellipsoid_exit(o, d, c, a):
    """Exit distance from inside an axis-aligned ellipsoid (centre c, semi-axes a)."""
    oc = (o - c) / a
    dd = d / a
    A = np.sum(dd * dd, -1)
    B = 2 * np.sum(oc * dd, -1)
    Cc = np.sum(oc * oc, -1) - 1.0
    disc = np.clip(B * B - 4 * A * Cc, 0, None)
    return (-B + np.sqrt(disc)) / (2 * A)


class RadialHead(Head):
    """Star-shaped union, sampled along rays from the star centre."""

    NECK_TOP_Y = -40.0           # the neck solid ends here, inside the skull base
    NECK_FADE = (-58.0, 25.0)    # exits above this height are pulled in (by up to this many mm at NECK_TOP_Y)

    def _neck_section(self, p):
        """Neck axis point under p (N, 3), offset of p from it, and the section's semi-axes (no bulge)."""
        P = self.P
        top = np.array(P.neck_top)
        bas = np.array(P.neck_base)
        p0, p1 = bas[:3], top[:3]                      # axis through the two ellipse centres
        length = np.linalg.norm(p1 - p0)
        ax = (p1 - p0) / length
        s = (p - p0) @ ax
        fr = np.clip(s / length, -0.5, 1.6)
        c = p0 + s[..., None] * ax
        # above the neck top the axis keeps its sideways position: running the photo-measured 3 mm tilt on
        # up to the skull base pushed the neck out through the side of the head on +x only (temple crease)
        c[..., 0] = p0[0] + np.minimum(s, length) * ax[0]
        r = p - c
        axx = bas[3] + (top[3] - bas[3]) * fr
        azz = bas[4] + (top[4] - bas[4]) * fr
        # above the jaw line the neck runs on into the skull base behind the ears (SCM to the
        # mastoid): it keeps its width at the sides and only its front recedes under the chin
        up = np.clip((fr - 1.0) / 0.6, 0, 1)
        front = np.clip(r[..., 2] / np.maximum(azz, 1.0), 0, 1)
        azz = azz - 10.0 * up * front
        # round 13: the front half's semi-axis is smaller under the jaw (HeadParams.neck_front_recede). Two half
        # ellipses with the same x semi-axis meet with a vertical tangent at the sides (r_z = 0): C1, and the
        # frontal outline (the sides) is unchanged.
        D = self.neck_recede(p[..., 1]) * self.neck_spread(r[..., 0], r[..., 2])
        azz = np.where(r[..., 2] > 0.0, np.maximum(azz - D, 8.0), azz)
        return c, r, axx, azz

    def neck_spread(self, rx, rz):
        """Share (0..1) of the neck front's recession at a point offset (rx, rz) from the neck's axis
        (HeadParams.neck_front_spread: by the cosine of its direction from straight ahead)."""
        c0, c1 = self.P.neck_front_spread
        rx, rz = np.asarray(rx, float), np.asarray(rz, float)
        return smoothstep_(c0, c1, rz / np.maximum(np.hypot(rx, rz), 1e-6))

    def neck_recede(self, y):
        """How much smaller the radial solid's neck front semi-axis is at height y (mm; HeadParams.neck_front_recede)."""
        D, y_hi, y_hi0, y_lo, y_lo0 = self.P.neck_front_recede
        return D * smoothstep_(y_hi0, y_hi, np.asarray(y, float))

    def neck_front_restore(self, p):
        """Forward (z) displacement (N,) of mesh vertices on the neck's front half below the throat
        (HeadParams.neck_front_recede): the solid's front semi-axis there is (front - D); this maps it onto
        (front - D + E(y)), E rising from 0 at y_lo to D at y_lo0, proportional to the vertex's z offset from the
        neck's axis (the sides, r_z = 0, stay). Applied by head.py after the radial sampling."""
        D, y_hi, y_hi0, y_lo, y_lo0 = self.P.neck_front_recede
        p = np.atleast_2d(np.asarray(p, float))
        if not D:
            return np.zeros(len(p))
        c, r, axx, azz = self._neck_section(p)
        E = D * self.neck_spread(r[:, 0], r[:, 2]) * (1.0 - smoothstep_(y_lo0, y_lo, p[:, 1]))
        return np.where(r[:, 2] > 0.0, r[:, 2] * E / np.maximum(azz, 1.0), 0.0)

    def neck_bulge_offset(self, p):
        """Sideways (x) displacement (N,) that widens the neck where the photo shows it between the hood
        rim and the tee collar (HeadParams.neck_bulge). Applied to the mesh vertices by head.py: inside
        the radial solid the bulge's upper flank was hidden from the star centre (no samples there,
        20 mm triangles across it: vertical ribbing). Smooth in height and azimuth: the section's x
        semi-axis grows by amp, i.e. a point moves by amp * (its x offset / semi-axis)."""
        P = self.P
        amp, yc_neg, yc_pos, flat, taper = P.neck_bulge
        p = np.atleast_2d(np.asarray(p, float))
        if not amp:
            return np.zeros(len(p))
        c, r, axx, azz = self._neck_section(p)
        side = np.clip(0.5 + r[:, 0] / 40.0, 0, 1)
        yc = yc_neg + (yc_pos - yc_neg) * side * side * (3 - 2 * side)
        # same half-width as the photo-fitted band (flat + taper / 2 from its centre), but a 2.1x longer,
        # gentler taper: the 14 mm smoothstep bent the neck's side by ~27 deg per mesh row at its ends
        half = flat + 0.5 * taper
        taper2 = taper * NECK_BULGE_TAPER_SCALE
        t = np.clip((np.abs(p[:, 1] - yc) - (half - 0.5 * taper2)) / taper2, 0, 1)
        prof = 1 - t * t * (3 - 2 * t)
        # the long lower tail must not reach the tee collar (common.NECK_BASE, y -193)
        prof = prof * smoothstep_(P.neck_base[1] + 3.0, P.neck_base[1] + 16.0, p[:, 1])
        return amp * prof * np.clip(r[:, 0] / np.maximum(axx, 1.0), -1.0, 1.0)

    def neck_exit(self, o, d):
        P = self.P

        def inside(p):
            shp = p.shape
            c, r, axx, azz = self._neck_section(p.reshape(-1, 3))
            q = (r[:, 0] / axx) ** 2 + (r[:, 2] / azz) ** 2
            q = q.reshape(shp[:-1])
            return (q <= 1.0) & (p[..., 1] >= P.neck_bottom) & (p[..., 1] <= self.NECK_TOP_Y)
        return self._march(o, d, inside, tmax=320.0)

    def vault_exit(self, o, d):
        P = self.P
        t = _ray_ellipsoid_exit(o, d, np.array(P.vault_c), np.array(P.vault_a))
        p = o + d * t[:, None]
        # below the brow and in front, the vault tapers gently behind the face block (an egg,
        # not a cliff): eye sockets and cheeks belong to the face
        def ss(e0, e1, v):
            u = np.clip((v - e0) / (e1 - e0), 0, 1)
            return u * u * (3 - 2 * u)
        m = ss(22.0, -10.0, p[:, 1]) * ss(-50.0, -15.0, p[:, 2])
        low = ss(-25.0, -60.0, p[:, 1]) * ss(-80.0, -50.0, p[:, 2])
        return t * (1.0 - 0.17 * np.clip(m + low, 0, 1))

    def face_gap(self, p):
        """Signed 'inside' measure of the face block in ~mm (> 0 inside). The constraints
        (front surface, jaw underside, oval side/back, bounding ellipsoid) are combined with
        smooth minima so the jawline and the cheek sides are rounded, not creased."""
        x, y, z = p[..., 0], p[..., 1], p[..., 2]
        P = self.P
        g_front = self.front(x, y) - z
        g_jaw = y - self.jaw_y(x, z)
        W, zs = self.outline(y)
        zb = P.face_back_z
        u = np.minimum(z - zs, 0.0) / (zs - zb)
        g_side = (1.0 - (x / np.maximum(W, 1.0)) ** 2 - u ** 2) * 0.5 * np.maximum(W, 1.0)
        c, a = P.face_bound_c, P.face_bound_a
        q = ((x - c[0]) / a[0]) ** 2 + ((y - c[1]) / a[1]) ** 2 + ((z - c[2]) / a[2]) ** 2
        g_bound = (1.0 - q) * 40.0
        # above the brow the face block gives way to the vault (forehead = scalp contract)
        y_top = P.face_top_y - P.face_top_drop * (x / 60.0) ** 2
        g_top = (y_top - y) * 0.6
        g = smin(g_front, g_jaw, P.k_jaw)
        g = smin(g, g_side, 5.0)
        g = smin(g, g_top, 9.0)
        return smin(g, g_bound, 8.0)

    def face_inside(self, p):
        return self.face_gap(p) > 0.0


    def face_exit(self, o, d):
        """Exit distance along each ray: march on the gap, then bisection on its zero."""
        return self._march(o, d, self.face_inside, tmax=200.0)

    @staticmethod
    def _march(o, d, inside_fn, tmax=200.0, step=0.6):
        """First exit distance from a solid along rays (o inside). Coarse march + bisection."""
        n = len(d)
        ts = np.arange(1.0, tmax, step)
        last_in = np.zeros(n)
        found = np.zeros(n, bool)
        exit_t = np.full(n, 0.0)
        chunk = 48
        for k in range(0, len(ts), chunk):
            tt = ts[k:k + chunk]
            pts = o[None, None, :] + d[:, None, :] * tt[None, :, None]
            ins = inside_fn(pts)
            # first outside sample after an inside one, per ray
            for j in range(len(tt)):
                newly_out = (~ins[:, j]) & (~found) & (last_in > 0)
                exit_t = np.where(newly_out, tt[j], exit_t)
                found |= newly_out
                last_in = np.where(ins[:, j] & ~found, tt[j], last_in)
            if found.all():
                break
        # bisection between last inside and first outside
        lo = np.where(found, exit_t - step, last_in)
        hi = np.where(found, exit_t, last_in)
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            ins = inside_fn(o[None, :] + d * mid[:, None])
            lo = np.where(ins, mid, lo)
            hi = np.where(ins, hi, mid)
        r = 0.5 * (lo + hi)
        return np.where(found | (last_in > 0), r, 0.0)

    def radius(self, d):
        """Radial distance of the head surface from the star centre along unit dirs d (N, 3)."""
        P = self.P
        o = np.array(P.star, float)
        rf = self.face_exit(o, d)
        rv = self.vault_exit(o, d)
        rn = self.neck_exit(o, d)
        # the neck solid stops at NECK_TOP_Y: rays just below that end exit it at full radius, rays just above
        # miss it (exit 0). Where its side sits within the blend width under the surface (the temple, behind
        # the cheek) that jump showed as a 1.5 mm step and a sawtooth crease. Fade such exits well under the
        # surface before the end: the blend then never sees the jump.
        y0, pull = self.NECK_FADE
        ye = o[1] + d[:, 1] * rn
        u = np.clip((ye - y0) / (self.NECK_TOP_Y - y0), 0, 1) * (rn > 0)
        rn = rn - pull * u * u * (3 - 2 * u)
        r = smax(rf, rv, P.k_face_vault)
        # under the jaw the neck meets the face with a tighter blend than at the nape
        k = P.k_face_neck + (P.k_vault_neck - P.k_face_neck) * np.clip(-d[:, 2] * 1.5 + 0.5, 0, 1)
        # ... but no crease where the jaw's underside meets the neck (rays pointing down and forward; not the neck's
        # sides beside the jaw, which the photo camera sees by the outline: there the wider blend lit a light stripe)
        under = (smoothstep_(0.55, 0.8, -d[:, 1]) * smoothstep_(-0.3, 0.1, d[:, 2])
                 * smoothstep_(0.48, 0.30, np.abs(d[:, 0])))
        k = k + (P.k_jaw_neck - k) * under
        r = smax(r, rn, k)
        return r, {'face': rf, 'vault': rv, 'neck': rn}

    def points(self, d):
        r, parts = self.radius(d)
        return np.array(self.P.star) + d * r[:, None], parts


# ----------------------------------------------------------------------------- the ears
# Each ear is one closed, smooth shell in its local frame (mm): u from the face toward the back of the ear, v up from
# the lobe's bottom, w outward (the lateral side, the one the photo camera sees). A mid-surface - the cartilage plate
# with its helix, scapha, antihelix, concha, tragus and antitragus, and the lobe - carries a thickness: the lateral and
# the cranial (back) surfaces are the plate +- half of it, so the back shows the front's relief in reverse (the
# helix's roll, the concha's eminence) instead of a flat slab. The free margin is rolled (half a turn, EAR_RIM mm
# out), so the outline is round from every side (a single strip joining the two surfaces' outlines read as a thick
# slab edge and broke the silhouette into a V at the lobe); along the face-side margin the plate bends into the head
# (EAR_ROOT_DIVE), so the ear grows out of it. head.py places, sizes and fits the shell to the photo (build_ears) and
# lays its two islands out in the texture (ear_atlas_loops).
EAR_C = (15.0, 31.0)            # outline centre (u, v)
EAR_N_ANG = 112                 # samples around the outline (~1.3 mm apart along the rim)
EAR_N_FRONT = 30                # rings over the lateral surface (centre -> rim, denser toward the rim)
EAR_N_RIM = 10                  # segments around the rolled rim (half a turn)
EAR_N_BACK = 20                 # rings over the cranial surface
EAR_RIM = 1.7                   # mm: the rolled rim's radial half-width
EAR_ROOT_DIVE = 2.0             # mm the plate bends toward the head at its face-side margin
EAR_ATTACH_U = (17.0, 7.0)      # mm (u): the cranial side's anterior part grows out of the head (head.py draws it in)
EAR_ATTACH_T = (0.3, 1.0)       # radial fraction: ... and so does the lateral side toward the face-side margin
EAR_RIM_FLAT = 0.70             # radial fraction from which the plate's slope at the rim is taken out (zero at t = 1),
                                # so both surfaces meet the rolled rim tangentially: the tragus, the lobe's base and the
                                # root's dive met it at 24-30 deg (a ridge down the lobe at the photo framing)


def ear_outline(a):
    """Radius (mm) of the ear's outline around EAR_C at angle a (0 = +u, toward the back; pi/2 = up)."""
    a = np.asarray(a, float)
    rx = np.where(np.cos(a) > 0, 17.5, 12.0)
    ry = np.where(np.sin(a) > 0, 30.0, 31.0)
    r = 1.0 / np.sqrt((np.cos(a) / rx) ** 2 + (np.sin(a) / ry) ** 2)
    # narrower lobe neck, fuller top-back
    return r * (1.0 - 0.12 * np.exp(-((a - 4.3) / 0.35) ** 2) + 0.05 * np.exp(-((a - 0.9) / 0.6) ** 2))


EAR_FACE_UP = (99.0, 154.0)     # deg (outline angle, 0 = toward the back, 90 = up): the helix's root is attached from
                                # here (ramp) ...
EAR_FACE_LOW = (250.0, 274.0)   # ... down the tragus and the lobe's front to here: the photo's lobe meets the cheek at its
                                # lowest point ('attach_bottom', ~265 deg on the fitted ears; a free lobe margin there
                                # showed as a ridge down the lobe at the photo framing)


def ear_face(a):
    """1 along the ear's face-side margin (where it is attached: the helix's root, the tragus, the lobe's front), 0 along
    its free margin; smooth ramps in between (a short one broke the rim into a notch)."""
    d = np.degrees(np.mod(np.asarray(a, float), 2.0 * np.pi))
    return np.where(d <= 180.0, smoothstep_(*EAR_FACE_UP, d), 1.0 - smoothstep_(*EAR_FACE_LOW, d))


def ear_rim_flat(t):
    """h(t) (ear_shell): 0 up to EAR_RIM_FLAT, then (1 - t0) s^2 / 2 (s the fraction of the last stretch), so h'(1) = 1:
    m - m'(1) h(t) has zero slope at the rim and the same value and slope wherever t <= EAR_RIM_FLAT."""
    t0 = EAR_RIM_FLAT
    s = np.clip((np.asarray(t, float) - t0) / (1.0 - t0), 0.0, 1.0)
    return 0.5 * (1.0 - t0) * s * s


def ear_plate(t, a, u, v):
    """The ear's mid-surface height m (mm, along +w) and thickness T (mm) at radial fraction t (0 the centre .. 1 where
    the rolled rim starts), angle a and planar position (u, v). Smooth everywhere (no masks with steps)."""
    sa, ca = np.sin(a), np.cos(a)
    lobe = smoothstep_(15.0, 5.0, v)                    # the lobe: no cartilage (no helix fold, a soft pad)
    face = ear_face(a)                                  # the face-side margin (tragus, the helix's root, the lobe's base)
    m = (2.3 * np.exp(-((t - 1.0) / 0.10) ** 2) * (1.0 - 0.7 * lobe) * (1.0 - 0.85 * face)         # helix (free margin)
         - 1.3 * np.exp(-((t - 0.80) / 0.07) ** 2) * (1.0 - lobe) * (1.0 - face)                    # scapha
         + 1.9 * np.exp(-((t - 0.60) / 0.09) ** 2) * smoothstep_(-0.6, -0.1, sa) * (1.0 - face)     # antihelix
         - 5.0 * np.exp(-(((u - 7.0) / 7.0) ** 2 + ((v - 27.0) / 9.0) ** 2))                         # concha
         + 2.0 * np.exp(-(((u - 2.0) / 2.6) ** 2 + ((v - 23.0) / 3.6) ** 2))                         # tragus
         + 1.4 * np.exp(-(((u - 11.0) / 3.5) ** 2 + ((v - 14.0) / 3.0) ** 2))                        # antitragus
         + 0.8 * np.exp(-(((u - 12.0) / 7.0) ** 2 + ((v - 6.0) / 6.0) ** 2)))                        # lobe
    m = m - EAR_ROOT_DIVE * face * t * t
    T = 2.6 + 2.4 * lobe + 0.8 * np.exp(-((t - 1.0) / 0.12) ** 2)
    return m, T


def ear_shell():
    """The ear's closed shell in its local frame (see EAR_*). Returns a dict: V (N, 3) = (u, v, w); F, the faces (quads,
    and triangle fans at the two centres), outward-wound in the (u, v, w) frame; cls per face (0 lateral, 1 cranial,
    2 the rim's lateral half, 3 its cranial half); 'isl' per face (0 the lateral island: classes 0 and 2, 1 the cranial
    one) and the islands' planar coordinates per vertex ('uv_isl': (2, N, 2), mm): each surface unrolled from its centre
    along the profile by arc length (the walls of the concha and the helix keep their texels; a planar map squeezed
    them into streaks), the rim's apex shared by both; 'sil': the rim's apex ring, the outline seen face-on."""
    na = EAR_N_ANG
    a = np.linspace(0.0, 2.0 * np.pi, na, endpoint=False)
    ca, sa = np.cos(a), np.sin(a)
    cx, cy = EAR_C
    Rin = ear_outline(a) - EAR_RIM
    tf = np.sin(0.5 * np.pi * np.arange(1, EAR_N_FRONT + 1) / EAR_N_FRONT)      # (0, 1], denser toward the rim
    tb = np.sin(0.5 * np.pi * np.arange(1, EAR_N_BACK + 1) / EAR_N_BACK)[::-1]
    prof = [(0, t) for t in tf] + [(1, math.pi * k / EAR_N_RIM) for k in range(1, EAR_N_RIM)] + [(2, t) for t in tb]
    npf = len(prof)
    # the plate's slope (per mm of t) where it meets the rim, taken out over the last stretch (ear_rim_flat)
    eps = 1e-3
    m1, T1 = ear_plate(np.ones(na), a, cx + Rin * ca, cy + Rin * sa)
    m0_, T0_ = ear_plate(np.full(na, 1.0 - eps), a, cx + (1.0 - eps) * Rin * ca, cy + (1.0 - eps) * Rin * sa)
    dm1, dT1 = (m1 - m0_) / eps, (T1 - T0_) / eps
    m1, T1 = m1 - dm1 * ear_rim_flat(1.0), T1 - dT1 * ear_rim_flat(1.0)
    G = np.zeros((npf, na, 3))
    for j, (kind, val) in enumerate(prof):
        if kind == 1:
            r = Rin + EAR_RIM * np.sin(val)
            w = m1 + 0.5 * T1 * np.cos(val)
        else:
            r = val * Rin
            m, T = ear_plate(np.full(na, val), a, cx + r * ca, cy + r * sa)
            m, T = m - dm1 * ear_rim_flat(val), T - dT1 * ear_rim_flat(val)
            w = m + (0.5 if kind == 0 else -0.5) * T
        G[j] = np.stack([cx + r * ca, cy + r * sa, w], -1)
    m0, T0 = ear_plate(np.zeros(1), np.zeros(1), np.array([cx]), np.array([cy]))
    c_lat = np.array([cx, cy, m0[0] + 0.5 * T0[0]])
    c_cra = np.array([cx, cy, m0[0] - 0.5 * T0[0]])
    V = np.vstack([G.reshape(-1, 3), c_lat, c_cra])
    i_lat, i_cra = npf * na, npf * na + 1
    idx = lambda j, i: j * na + (i % na)          # noqa: E731
    kinds = np.array([k for k, _ in prof])
    theta = np.array([v if k == 1 else (0.0 if k == 0 else math.pi) for k, v in prof])
    F, cls = [], []
    for i in range(na):
        F.append((i_lat, idx(0, i), idx(0, i + 1))); cls.append(0)
    for j in range(npf - 1):
        if kinds[j] == 0 and kinds[j + 1] == 0:
            c = 0
        elif kinds[j] == 2 and kinds[j + 1] == 2:
            c = 1
        else:
            c = 2 if 0.5 * (theta[j] + theta[j + 1]) < 0.5 * math.pi else 3
        for i in range(na):
            F.append((idx(j, i), idx(j + 1, i), idx(j + 1, i + 1), idx(j, i + 1))); cls.append(c)
    for i in range(na):
        F.append((i_cra, idx(npf - 1, i + 1), idx(npf - 1, i))); cls.append(1)
    cls = np.array(cls)
    j_apex = int(np.argmin(np.abs(theta - 0.5 * math.pi)))
    # islands: arc length along the profile from each surface's centre, laid along the angle's direction
    uv = np.zeros((2, len(V), 2))
    s = np.linalg.norm(G[0] - c_lat, axis=1)
    for j in range(0, j_apex + 1):
        if j:
            s = s + np.linalg.norm(G[j] - G[j - 1], axis=1)
        uv[0, j * na:(j + 1) * na] = np.stack([cx + s * ca, cy + s * sa], -1)
    s = np.linalg.norm(G[npf - 1] - c_cra, axis=1)
    for j in range(npf - 1, j_apex - 1, -1):
        if j < npf - 1:
            s = s + np.linalg.norm(G[j] - G[j + 1], axis=1)
        uv[1, j * na:(j + 1) * na] = np.stack([cx + s * ca, cy + s * sa], -1)
    uv[0, i_lat] = uv[1, i_cra] = (cx, cy)
    isl = np.where((cls == 0) | (cls == 2), 0, 1)
    # where the ear is attached (head.py draws these vertices in under the head's surface): the cranial side's
    # anterior part (behind the concha: the root, no free bump there), the rim and the lateral side along the
    # face-side margin
    fa = ear_face(a)
    att = np.zeros((npf, na))
    for j, (kind, val) in enumerate(prof):
        if kind == 0:
            att[j] = fa * smoothstep_(*EAR_ATTACH_T, val)
        elif kind == 1:
            att[j] = np.maximum(fa, smoothstep_(*EAR_ATTACH_U, G[j, :, 0]) * smoothstep_(0.5 * math.pi, math.pi, val))
        else:
            att[j] = np.maximum(fa * smoothstep_(*EAR_ATTACH_T, val), smoothstep_(*EAR_ATTACH_U, G[j, :, 0]))
    att = np.concatenate([att.ravel(), [0.0, float(smoothstep_(*EAR_ATTACH_U, np.array(cx)))]])
    return {'V': V, 'F': F, 'cls': cls, 'isl': isl, 'uv_isl': uv, 'sil': np.arange(j_apex * na, (j_apex + 1) * na),
            'n_ang': na, 'attach': att}
