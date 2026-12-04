"""Kyle's head mesh: KM_Head = face, scalp, neck and ears, one skin material.

Pipeline (numpy + Blender's constrained Delaunay):
1. Shape: ``head_shape.RadialHead`` (canonical frame, mm), with the eyeball centres taken
   from the photo (common.spec) so the lids fit the eyes built by eyes.py.
2. Pose: the canonical head is turned YAW_DEG toward Kyle's left and rolled ROLL_DEG, as
   measured on the photo, giving the photo-aligned head frame; that maps to the
   character frame (metres) around the corneal-apex midpoint.
3. Directions: graded samples (1.0 mm at the eyes and lips, 1.4 mm on the face, 2.2 mm to
   the outline, 2.6 / 5 mm elsewhere, 2.8 mm rings around the neck) plus constraint chains -
   both eye openings and the lip line, traced on the photo and cast onto the surface - are
   triangulated as a constrained Delaunay triangulation of their stereographic projection
   (= spherical Delaunay). Over each upper lid's pretarsal band (margin to crease) the face grid gives way to rows
   placed by where the blink takes them (lid_band_dirs: the band stretches 5-10x over the closed eye).
4. Every vertex is pushed out along its direction onto the surface (the neck's photo-fitted
   widening is then added sideways); the eye openings are cut along the traced contours and
   given lid margins that tuck in to the eyeball (edge-on to the photo camera along the upper
   lid and in the corners; the lower lid shows its wet margin).
5. Fit: the posed mesh's landmarks are projected through the photo camera and an RBF warp
   (applied across the view rays) moves nose, mouth, chin, cheeks and the face silhouette
   onto the photo's pixels; the traced chains are held fixed. Then the neck's sides behind the
   jaw widen to the photo's skin outline below the ear lobes (fit_neck_outline).
6. Blink shape keys rotate each upper lid down about its eyeball centre (the lower lid rises
   a quarter of the way), so the lids slide over the eyeball and never cut into it; closed,
   the margins' eyeball-side edges overlap behind the seam, and near the canthi both margins
   meet on a common seam (_corner_seam). The upper lid's skin moves only up to just below the photo's crease
   line (crease_arc: the crease is a fold and stays where it is, as on a real lid).
7. Ears (parametric shells: the photo fixes lobe, outer edge, flare and width, the height is
   anatomical), UVs (cylindrical for the head, the upper lids' moving skin mapped by its closed shape,
   lid_uv_shift; ear islands in the bottom band),
   vertex groups for the rig, and a temporary 'PhotoUV' for preview renders.
8. Lashes (KM_Lashes): one crossed card per lash clump, three staggered rows along each upper margin (forward-down
   over the lid edge as in the photo, longest and drooping over the outer two thirds, a few standing up) and a sparse
   row of short fine ones on each lower margin's front edge; the strands live in an atlas (lash_texture); the cards
   ride the lids with the same blink keys (build_lashes), and a ribbon that opens only as the lid closes draws the
   closed lash line (_seam_ribbon). Not occluders in the head-AO bake.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import head_shape as HS  # noqa: E402

YAW_DEG = 2.0        # face turned toward Kyle's left (+x): nose tip vs face-outline centre
ROLL_DEG = -0.74     # Kyle's left eye 0.8 mm lower than his right in the photo
EAR_DZ_PRIOR = 0.04  # px of contour error per mm^2 of ear-root depth offset (keeps both ears at anatomical depth)
EAR_HEIGHT_MM = 62.5  # ear height (adult male mean ~63 mm): the photo shows only the lower ears, hair covers the rest
EAR_FLARE_MEAN = 45.0  # deg: the ears' flare (how far the pinna turns out from the side of the head) is held near this
EAR_FLARE_PRIOR = 0.004  # ... at this many px of contour error per deg^2: a frontal photo hardly tells the flare (the
                         # left ear drifted to 59 deg, its back edge in front of the hair hanging behind it)
EAR_ATTACH_MM = 1.0   # mm under the head's surface the ear's attached parts are drawn (build_ears, head_shape.ear_shell)
PITCH_DEG = 0.0

LID_MARGIN_INNER = 0.15      # mm above the eyeball surface for the margin's inner edge (if eyes.py is missing)
LID_MARGIN_SLIDE = 0.35      # mm the lower margin's inner edge slides toward the opening (its visible wet line)
LID_ON_SURFACE_MM = 0.02     # fissure_chain: a lid-sphere hit farther than this from the head surface is cast on it
BLINK_CLOSE_FRAC = 0.22      # closed lids meet this fraction up from the lower margin
MARGIN_SEAL_DEG = 3.5        # closed, the margins' eyeball-side edges reach this far past the seam
CORNER_SEAM = (4.0, 7.0)     # mm from a canthus: closed, both margins meet on their mid-line within the first value,
                             # fading out by the second (HeadBuilder._corner_seam)
CORNER_SKIN_FALL = 2.5       # mm of lid skin above / below the margin that moves with the margin's corner correction
# upper lid in the blink (blink_offsets): the skin moves rigidly with the margin up to LID_RIGID_MM above it and not at
# all from LID_CREASE_GAP_MM below the photo's dark crease row (the crease is a fold: it stays where it is, as on a
# real lid), within LID_TOP_MM above the margin (near the canthi the crease rises away from the margin). Kyle's
# creases (face_texture.crease_rows, column by column) sit 1.6-4.6 mm (right) / 1.6-4.9 mm (left) above the margin
# over the central 70 % of the lid (arc on the head surface; lowest mid-lid and at the left eye's medial third, where
# the crease nearly meets the lash line: there LID_TOP_MM[0] decides); a fixed 1 -> 4 mm falloff dragged them down
# into a fold line over the closed lid, and the skin texture had to flatten Kyle's right crease to 0.15.
LID_RIGID_MM = 0.4
LID_CREASE_GAP_MM = 0.4
LID_TOP_MM = (0.9, 4.0)
# that narrow pretarsal band stretches 5-10x over the closed eye: it gets its own vertex rows (build_topology,
# lid_band_dirs) from the margin up to the crease (or LID_BAND_MAX_MM), placed so that CLOSED they lie LID_BAND_DS_MM
# apart (dense where the falloff stretches most), on columns LID_BAND_DX_PX photo px apart (the 1 mm face grid left
# one or two rows there: closed, one triangle spanned ~6 mm of the lid)
LID_BAND_DS_MM = 0.9
LID_BAND_DX_PX = 1.25
LID_BAND_MAX_MM = 4.4
# ... and its texture: the upper lids' moving skin is UV-mapped by its closed shape (HeadBuilder.lid_uv_shift), this
# share of the way, fading out within LID_UV_CORNER mm of the canthi
LID_UV_CLOSED = 1.0
LID_UV_CORNER = (0.5, 3.0)
CHAIN_SPACING = 0.75         # mm between constraint vertices
# neck outline beside the jaw (HeadBuilder.fit_neck_outline): photo rows per side (-1 = Kyle's right = photo left)
# where the photo's skin outline is the neck's side; the jaw in front of NECK_FIT_Z[0] (canonical z, mm) stays,
# behind NECK_FIT_Z[1] the neck widens fully (a 30 mm ramp: a 14 mm one tilted the side ~35 deg, a visible shelf);
# the widening fades out between the canonical heights NECK_FIT_Y_TAPER
NECK_FIT_ROWS = {-1: (848, 930), 1: (872, 930)}
NECK_FIT_Z = (-58.0, -88.0)
NECK_FIT_Y_TAPER = (-127.0, -138.0)
NECK_FIT_ONSET = 14.0        # mm the widening runs on (fading out) above the first row that needs it, behind the jaw
NECK_FIT_SMOOTH = 3.0        # mm: Gaussian smoothing of the widening's height profile
NECK_RINGS = (-204.0, -121.0, 2.8, 125.0)  # neck sample rings: lowest / highest height, spacing (mm), max azimuth (deg)


# ============================================================================ frames
def _rot_pose():
    y, r, p = (math.radians(a) for a in (YAW_DEG, ROLL_DEG, PITCH_DEG))
    Ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    Rz = np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    return Rz @ Ry @ Rx


R_POSE = _rot_pose()


def pose_weight(y_canon):
    """How much of the head pose a point takes: all of it above the jaw, none at the neck base
    (the neck twists; its base stays square with the body, on common.NECK_BASE)."""
    t = np.clip((np.asarray(y_canon, float) + 190.0) / 80.0, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _axis_angle(R):
    ang = math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2)))
    if ang < 1e-12:
        return np.array([0.0, 0.0, 1.0]), 0.0
    ax = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * math.sin(ang))
    return ax / np.linalg.norm(ax), ang


POSE_AXIS, POSE_ANGLE = _axis_angle(R_POSE)


def rotate_partial(p, w):
    """Rotate points p (N,3) by w (N,) times the pose rotation (Rodrigues about POSE_AXIS)."""
    a = POSE_ANGLE * np.asarray(w, float)[:, None]
    k = POSE_AXIS[None, :]
    c, s_ = np.cos(a), np.sin(a)
    return p * c + np.cross(k, p) * s_ + k * (p @ POSE_AXIS)[:, None] * (1 - c)


class Frames:
    """canonical (mm) <-> photo head frame (mm) <-> character frame (m). The pose fades out down the neck."""

    def __init__(self, spec):
        self.em = np.asarray(spec['eye_mid'], float)

    def canon_to_char(self, p):
        p = np.atleast_2d(p)
        h = rotate_partial(p, pose_weight(p[:, 1]))
        return np.stack([self.em[0] + h[:, 0] / 1000, self.em[1] - h[:, 2] / 1000, self.em[2] + h[:, 1] / 1000], -1)

    def char_to_canon(self, X):
        X = np.atleast_2d(X)
        h = np.stack([(X[:, 0] - self.em[0]) * 1000, (X[:, 2] - self.em[2]) * 1000, -(X[:, 1] - self.em[1]) * 1000], -1)
        return h @ R_POSE

    def dir_canon_to_char(self, d):
        h = np.atleast_2d(d) @ R_POSE.T
        return np.stack([h[:, 0], -h[:, 2], h[:, 1]], -1)

    def dir_char_to_canon(self, d):
        d = np.atleast_2d(d)
        h = np.stack([d[:, 0], d[:, 2], -d[:, 1]], -1)
        return h @ R_POSE


# ============================================================================ geometry helpers
def stereo(d):
    """Unit directions (N,3) -> stereographic plane from the back pole (0,0,-1)."""
    return d[:, :2] / (1.0 + d[:, 2:3])


def inv_stereo(s):
    s = np.atleast_2d(s)
    r2 = np.sum(s * s, 1, keepdims=True)
    d = np.concatenate([2 * s, 1 - r2], 1) / (1 + r2)
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def resample_polyline(pts, spacing, closed=False):
    pts = np.asarray(pts, float)
    if closed:
        pts = np.vstack([pts, pts[:1]])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    n = max(2, int(round(cum[-1] / spacing)))
    t = np.linspace(0, cum[-1], n + (0 if closed else 1), endpoint=not closed)
    out = np.stack([np.interp(t, cum, pts[:, k]) for k in range(pts.shape[1])], -1)
    return out


def point_in_poly(px, py, poly):
    poly = np.asarray(poly, float)
    inside = np.zeros(np.shape(px), bool)
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i]
        xj, yj = poly[j]
        cond = ((yi > py) != (yj > py)) & (px < (xj - xi) * (py - yi) / (yj - yi + 1e-12) + xi)
        inside ^= cond
        j = i
    return inside


def hex_grid(x0, x1, y0, y1, h, jitter_seed=None):
    dy = h * math.sqrt(3) / 2
    ys = np.arange(y0, y1 + dy, dy)
    pts = []
    for k, y in enumerate(ys):
        xs = np.arange(x0 + (h / 2 if k % 2 else 0), x1 + h, h)
        pts.append(np.stack([xs, np.full_like(xs, y)], -1))
    pts = np.concatenate(pts)
    if jitter_seed is not None:
        rng = np.random.default_rng(jitter_seed)
        pts += rng.normal(0, 0.06 * h, pts.shape)
    return pts


def fibonacci_dirs(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = math.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(th) * np.sin(phi), np.cos(phi), np.sin(th) * np.sin(phi)], -1)   # y up


# ============================================================================ the builder
class HeadBuilder:
    def __init__(self):
        self.spec = C.spec()
        # the eyes a little bigger (the user, round 5; head_shape.EyeOpening): the head's eye openings, pretarsal bands
        # and crease rows follow the opened lids; what is measured on the photo itself reads the traced ones
        self.L_traced = C.landmarks()
        self.L = HS.opened_eyes(self.L_traced)
        self.F = Frames(self.spec)
        P = HS.HeadParams()
        for side, key in ((1, 'eye_L'), (-1, 'eye_R')):
            c = self.F.char_to_canon(self.spec[f'eye_center_{"L" if side > 0 else "R"}'])[0]
            setattr(P, key, tuple(c))
        self.H = HS.RadialHead(P)
        self.S = np.array(P.star, float)
        self.log = []

    def note(self, msg):
        print(f'[head] {msg}', flush=True)
        self.log.append(msg)

    # ------------------------------------------------------------------ casting
    def surface_along(self, d):
        r, _ = self.H.radius(d)
        return self.S + d * r[:, None]

    def cast_pixels(self, uv, iters=26):
        """Photo pixels -> canonical points on the head surface (first hit from the camera)."""
        uv = np.atleast_2d(uv)
        cam = self.F.char_to_canon(C.CAM_CHAR)[0]
        rays = self.F.dir_char_to_canon(C.pixel_ray(uv))
        # bracket: t_out near the camera (outside), t_in beyond the face plane (inside the head)
        t_eye = np.linalg.norm(cam)                     # ~ 1312 mm to the corneal plane
        lo = np.full(len(uv), t_eye - 120.0)
        hi = np.full(len(uv), t_eye + 60.0)

        def inside(t):
            p = cam + rays * t[:, None]
            v = p - self.S
            r = np.linalg.norm(v, axis=1)
            R, _ = self.H.radius(v / r[:, None])
            return r < R
        assert not inside(lo).any(), 'camera-side bracket inside the head'
        ok = inside(hi)
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            m = inside(mid)
            hi = np.where(m, mid, hi)
            lo = np.where(m, lo, mid)
        return cam + rays * (0.5 * (lo + hi))[:, None], ok

    def cast_on_sphere(self, uv, center_canon, radius):
        cam = self.F.char_to_canon(C.CAM_CHAR)[0]
        rays = self.F.dir_char_to_canon(C.pixel_ray(uv))
        oc = cam - center_canon
        b = np.sum(rays * oc, 1)
        c = np.sum(oc * oc) - radius ** 2
        disc = b * b - c
        t = -b - np.sqrt(np.clip(disc, 0, None))
        return cam + rays * t[:, None], disc > 0

    # ------------------------------------------------------------------ chains from the photo
    def fissure_chain(self, side):
        e = self.L['eye_L' if side > 0 else 'eye_R']
        up = np.array(e['upper'], float)
        lo = np.array(e['lower'], float)
        loop_px = np.vstack([up, lo[::-1][1:-1]])                 # closed loop, lateral->medial->lateral
        # resample in pixel space (~CHAIN_SPACING mm at 0.5 mm/px)
        loop_px = resample_polyline(loop_px, CHAIN_SPACING / 0.502, closed=True)
        ec = self.H.eye_center(side)
        pts, hit = self.cast_on_sphere(loop_px, ec, self.H.P.lid_r)
        # keep a lid-sphere hit only where it is the head surface: build_vertices re-casts every vertex along its
        # star direction (surface_along), and a hit inside the face moved off its camera ray. Kyle's right lid sphere
        # lies up to 3 mm inside the face near the outer canthus: there the outline zigzagged 2-3 px across the traced
        # lid (a pleated margin strip: light streaks in the corner of the eye) and both outlines strayed up to 2.9 px
        # from the traced lids. Elsewhere (and at the canthi, outside the sphere's silhouette): the full surface
        v = pts - self.S
        r = np.linalg.norm(v, axis=1)
        on = hit & (np.abs(r - self.H.radius(v / np.maximum(r, 1e-9)[:, None])[0]) < LID_ON_SURFACE_MM)
        if not on.all():
            alt, _ = self.cast_pixels(loop_px[~on])
            pts[~on] = alt
        return pts, loop_px

    # ------------------------------------------------------------------ upper lid: margin, crease, pretarsal band
    @staticmethod
    def _split_margins(rel):
        """A fissure loop's upper and lower margins (index sequences canthus to canthus; the canthi are the loop's
        min / max eye-local x), from eye-local points rel."""
        lphi = np.arctan2(rel[:, 1], rel[:, 2])
        lx = rel[:, 0]
        i0, i1 = int(np.argmin(lx)), int(np.argmax(lx))
        n = len(rel)
        seq_a = [(i0 + k) % n for k in range((i1 - i0) % n + 1)]
        seq_b = [(i1 + k) % n for k in range((i0 - i1) % n + 1)]
        return (seq_a, seq_b) if np.mean(lphi[seq_a]) > np.mean(lphi[seq_b]) else (seq_b, seq_a)

    @staticmethod
    def _curve_x_phi(rel_seq):
        """(x, elevation phi) of a margin, sorted by eye-local x."""
        o = np.argsort(rel_seq[:, 0])
        r = rel_seq[o]
        return r[:, 0], np.arctan2(r[:, 1], r[:, 2])

    def crease_px(self, side):
        """The photo's dark crease line over one upper lid (photo px, sorted by x): face_texture.crease_rows, the
        traced crease (landmarks eye_*.crease) moved column by column onto the dark line (it runs 0-4 px below the
        trace); the skin bake keeps the photo's crease on that line. Measured on the photo with the traced lids, then
        moved where the eye's opening (head_shape.EyeOpening) takes it: the skin texture shows it there."""
        if not hasattr(self, '_crease_rows'):
            import face_texture as FT
            rows = FT.crease_rows(C.photo(), self.L_traced)
            ops = HS.photo_eye_openings(self.L_traced)
            self._crease_rows = {e: (xs, ops[e].derived_y(xs, ys)) for e, (xs, ys) in rows.items()}
        xs, ys = self._crease_rows['eye_L' if side > 0 else 'eye_R']
        return np.stack([xs, ys], -1)

    def _arc_above(self, P, ec, ux, uphi):
        """Arc distance (mm) of canonical points P above an upper margin (ux, uphi), as blink_offsets measures it."""
        rel = P - ec
        x = np.clip(rel[:, 0], ux[0], ux[-1])
        return (np.arctan2(rel[:, 1], rel[:, 2]) - np.interp(x, ux, uphi)) * np.linalg.norm(rel, axis=1)

    def _cast_near(self, uv, center, half=6.0, iters=15):
        """cast_pixels for pixels near an eye: bisection in a +-half mm bracket around the ray's hit on the lid sphere
        (cast_pixels' own bracket where that bracket fails)."""
        uv = np.atleast_2d(uv)
        cam = self.F.char_to_canon(C.CAM_CHAR)[0]
        rays = self.F.dir_char_to_canon(C.pixel_ray(uv))
        oc = cam - center
        b = rays @ oc
        disc = b * b - (oc @ oc - self.H.P.lid_r ** 2)
        t0 = np.where(disc > 0, -b - np.sqrt(np.clip(disc, 0, None)), np.linalg.norm(oc))

        def inside(t):
            v = cam + rays * t[:, None] - self.S
            r = np.linalg.norm(v, axis=1)
            return r < self.H.radius(v / r[:, None])[0]
        lo, hi = t0 - half, t0 + half
        good = ~inside(lo) & inside(hi)
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            m = inside(mid)
            hi = np.where(m, mid, hi)
            lo = np.where(m, lo, mid)
        P = cam + rays * (0.5 * (lo + hi))[:, None]
        if not good.all():
            P[~good] = self.cast_pixels(uv[~good])[0]
        return P

    @staticmethod
    def lid_weight(above, top):
        """Upper-lid blink weight: 1 up to LID_RIGID_MM above the margin, smoothly 0 at top (mm, per vertex)."""
        w = np.where(above >= -0.05, np.clip(1.0 - (above - LID_RIGID_MM) / (top - LID_RIGID_MM), 0, 1), 0.0)
        return w * w * (3 - 2 * w)

    def lid_band_dirs(self, fis):
        """Directions (from the star) of the extra vertex rows over each upper lid's pretarsal band, from the margin up
        to the photo's crease row (at most LID_BAND_MAX_MM above the margin), on columns LID_BAND_DX_PX photo px
        apart. The rows are placed by where the blink takes them: closed, consecutive rows lie LID_BAND_DS_MM apart
        on the lid (the closed arc of a point a mm above the margin is a + travel * (1 - lid_weight(a)), the travel
        being the upper margin's closing arc), so they crowd where the falloff stretches the skin most. For each
        column a ladder of pixels above the traced margin is cast onto the surface and the rows are picked by arc."""
        out = []
        step = 0.5
        for side in (1, -1):
            ec = self.H.eye_center(side)
            rel = fis[side][0] - ec
            up_seq, lo_seq = self._split_margins(rel)
            ux, uphi = self._curve_x_phi(rel[up_seq])
            bx, bphi = self._curve_x_phi(rel[lo_seq])
            r_m = float(np.median(np.linalg.norm(rel[up_seq], axis=1)))
            chain = fis[side][0]
            e = self.L['eye_L' if side > 0 else 'eye_R']
            up = np.array(e['upper'], float)
            up = up[np.argsort(up[:, 0])]
            cr = self.crease_px(side)
            xs = np.arange(up[0, 0] + 1.0, up[-1, 0] - 1.0, LID_BAND_DX_PX)
            yu = np.interp(xs, up[:, 0], up[:, 1])
            yc = np.interp(xs, cr[:, 0], cr[:, 1])
            n_l = int(np.ceil(min(max(yu - yc) + 2.0, 16.0) / step))
            fine = 0.25 + step * np.arange(n_l)                   # px above the traced margin
            px = np.stack([np.repeat(xs, n_l), (yu[:, None] - fine[None, :]).ravel()], -1)
            P = self._cast_near(px, ec)
            arc = self._arc_above(P, ec, ux, uphi).reshape(len(xs), n_l)
            P = P.reshape(len(xs), n_l, 3)
            for j in range(len(xs)):
                a = arc[j]
                inc = np.concatenate([[True], np.diff(a) > 1e-3])
                m = int(np.argmin(inc)) if not inc.all() else n_l     # the ladder while the arc grows
                a, f_ = a[:m], fine[:m]
                if m < 3:
                    continue
                a_cr = float(np.interp(yu[j] - yc[j], f_, a))
                a_max = min(a_cr, LID_BAND_MAX_MM, float(a[-1]))
                if a_max < 0.6:
                    continue
                xe = float(np.clip((P[j, 0] - ec)[0], ux[0], ux[-1]))
                travel = (1.0 - BLINK_CLOSE_FRAC) * max(np.interp(xe, ux, uphi) - np.interp(xe, bx, bphi), 0.0) * r_m
                top = float(np.clip(a_cr - LID_CREASE_GAP_MM, *LID_TOP_MM))
                aa = np.linspace(0.0, a_max, 600)
                s_cl = aa + travel * (1.0 - self.lid_weight(aa, top))      # closed arc above the closed margin
                for s_k in np.arange(LID_BAND_DS_MM, s_cl[-1] - 0.35 * LID_BAND_DS_MM, LID_BAND_DS_MM):
                    a_k = float(np.interp(s_k, s_cl, aa))
                    if a_k < a[0] + 0.1:                               # (the ladder starts above it: canthi)
                        continue
                    t = float(np.interp(a_k, a, f_))
                    i = int(np.clip(np.searchsorted(f_, t), 1, m - 1))
                    g = (t - f_[i - 1]) / (f_[i] - f_[i - 1])
                    q = P[j, i - 1] * (1 - g) + P[j, i] * g
                    if np.min(np.linalg.norm(chain - q, axis=1)) > 0.25:     # (not on top of the margin chain)
                        out.append(q)
        Q = np.array(out)
        d = Q - self.S
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    def _cast_mesh(self, uv, center, radius):
        """Photo pixels -> first hit on the current mesh (self.V, self.faces) among the faces within radius mm of
        center (canonical); NaN where a ray misses."""
        cam = self.F.char_to_canon(C.CAM_CHAR)[0]
        rays = self.F.dir_char_to_canon(C.pixel_ray(np.atleast_2d(uv)))
        V = self.V
        tri = np.array([(f[0], f[k], f[k + 1]) for f in self.faces for k in range(1, len(f) - 1)], np.int64)
        tri = tri[np.linalg.norm(V[tri].mean(1) - center, axis=1) < radius]
        A, B, Cc = V[tri[:, 0]], V[tri[:, 1]], V[tri[:, 2]]
        e1, e2 = B - A, Cc - A
        T = cam - A
        Q = np.cross(T, e1)
        out = np.full((len(rays), 3), np.nan)
        for i, r in enumerate(rays):
            p = np.cross(r, e2)
            det = np.einsum('ij,ij->i', e1, p)
            ok = np.abs(det) > 1e-12
            inv = 1.0 / np.where(ok, det, 1.0)
            u = np.einsum('ij,ij->i', T, p) * inv
            v = (Q @ r) * inv
            t = np.einsum('ij,ij->i', e2, Q) * inv
            hit = ok & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (t > 0)
            if hit.any():
                out[i] = cam + r * np.min(t[hit])
        return out

    def crease_arc(self, side, ux, uphi):
        """The photo's crease row over one upper lid on the finished mesh: (eye-local x, arc mm above the upper
        margin), sorted by x and lightly smoothed (blink_offsets' 'above' units)."""
        ec = self.H.eye_center(side)
        P = self._cast_mesh(resample_polyline(self.crease_px(side), 1.0), ec, 24.0)
        P = P[np.isfinite(P).all(1)]
        if len(P) < 8:
            C.degraded('head', f'crease row of eye {side:+d} missed the mesh: the upper lid falls off over '
                               f'{LID_TOP_MM[1]:.1f} mm')
            return np.array([ux[0], ux[-1]]), np.full(2, LID_TOP_MM[1] + LID_CREASE_GAP_MM)
        x = (P - ec)[:, 0]
        arc = self._arc_above(P, ec, ux, uphi)
        o = np.argsort(x)
        x, arc = x[o], arc[o]
        k = np.exp(-0.5 * ((x[:, None] - x[None, :]) / 0.8) ** 2)
        return x, (k @ arc) / k.sum(1)

    def lip_chain(self):
        px = np.array(self.L['mouth']['lip_line'], float)
        px = resample_polyline(px, CHAIN_SPACING / 0.502)
        pts, ok = self.cast_pixels(px)
        return pts, px

    # ------------------------------------------------------------------ sampling + CDT
    def build_topology(self):
        t0 = time.time()
        H, P = self.H, self.H.P
        S = self.S
        samples = []      # (dir, level spacing)

        def face_dirs(xy):
            z = H.front(xy[:, 0], xy[:, 1])
            p = np.column_stack([xy, z]) - S
            return p / np.linalg.norm(p, axis=1, keepdims=True)

        W = lambda y: H.outline(y)[0]  # noqa: E731
        ec = [H.eye_center(1), H.eye_center(-1)]

        def zone_eye(x, y, grow=0.0):
            return np.any([((x - c[0]) / (19 + grow)) ** 2 + ((y - c[1]) / (11 + grow)) ** 2 < 1 for c in ec], 0)

        def zone_mouth(x, y, grow=0.0):
            return ((x / (33 + grow)) ** 2 + ((y + 68.5) / (15 + grow)) ** 2) < 1

        def zone_center(x, y, grow=0.0):
            return (np.abs(x) < 50 + grow) & (y > -108 - grow) & (y < 16 + grow)

        def in_face(x, y, margin):
            return (np.abs(x) < W(y) - margin) & (y > -116.0 + margin * 0.3) & (y < 44)

        lv = []
        g = hex_grid(-60, 60, -20, 14, 1.0, 1)
        lv.append((g[zone_eye(g[:, 0], g[:, 1])], 1.0))
        g = hex_grid(-40, 40, -88, -50, 1.0, 2)
        lv.append((g[zone_mouth(g[:, 0], g[:, 1])], 1.0))
        g = hex_grid(-60, 60, -112, 20, 1.4, 3)
        m = zone_center(g[:, 0], g[:, 1]) & ~zone_eye(g[:, 0], g[:, 1], 1.2) & ~zone_mouth(g[:, 0], g[:, 1], 1.2) & in_face(g[:, 0], g[:, 1], 1.5)
        lv.append((g[m], 1.4))
        g = hex_grid(-80, 80, -118, 46, 2.2, 4)
        m = in_face(g[:, 0], g[:, 1], 1.0) & ~zone_center(g[:, 0], g[:, 1], 1.8)
        lv.append((g[m], 2.2))
        face_xy = np.concatenate([a for a, _ in lv])
        face_d = face_dirs(face_xy)
        face_h = np.concatenate([np.full(len(a), h) for a, h in lv])

        # chains
        fis = {s: self.fissure_chain(s) for s in (1, -1)}
        lip_pts, lip_px = self.lip_chain()
        chains = []
        for s in (1, -1):
            pts = fis[s][0]
            dd = pts - S
            chains.append(('fissure_L' if s > 0 else 'fissure_R', dd / np.linalg.norm(dd, axis=1, keepdims=True), True))
        dd = lip_pts - S
        chains.append(('lip', dd / np.linalg.norm(dd, axis=1, keepdims=True), False))

        # remove face samples inside the eye openings and too close to any chain
        st_face = stereo(face_d)
        keep = np.ones(len(face_d), bool)
        for name, cd, closed in chains:
            sc = stereo(cd)
            if closed:
                keep &= ~point_in_poly(st_face[:, 0], st_face[:, 1], sc)
            dmin = np.min(np.linalg.norm(st_face[:, None, :] - sc[None, :, :], axis=2), axis=1)
            # stereographic scale near the face ~ 2 / (1 + |s|^2) / R  per mm
            scale = 2.0 / (1 + np.sum(st_face ** 2, 1)) * 95.0
            keep &= dmin * scale > 0.55 * face_h
        face_d, face_h = face_d[keep], face_h[keep]
        # the upper lids' pretarsal bands (they stretch 4-8x over the closed eyes): own rows (lid_band_dirs) instead
        # of the face grid there
        band_d = self.lid_band_dirs(fis)
        st_face, st_band = stereo(face_d), stereo(band_d)
        scale = 2.0 / (1 + np.sum(st_face ** 2, 1)) * 95.0
        dmin = np.min(np.linalg.norm(st_face[:, None, :] - st_band[None, :, :], axis=2), axis=1)
        keep = dmin * scale > 0.5 * face_h
        face_d = np.vstack([face_d[keep], band_d])
        face_h = np.concatenate([face_h[keep], np.full(len(band_d), 0.5)])
        self.note(f'upper-lid bands: {len(band_d)} vertices ({int((~keep).sum())} face samples replaced)')

        # mid and coarse directions for the rest of the head
        mid = fibonacci_dirs(26000)
        mid = mid[(mid[:, 1] < 0.55) & (mid[:, 2] > -0.55)]
        coarse = fibonacci_dirs(5200)

        def drop_near(cand, ref, ref_h, factor):
            from mathutils.kdtree import KDTree
            kd = KDTree(len(ref))
            for i, v in enumerate(ref):
                kd.insert((float(v[0]), float(v[1]), float(v[2])), i)
            kd.balance()
            out = []
            for v in cand:
                co, idx, dist = kd.find((float(v[0]), float(v[1]), float(v[2])))
                out.append(dist * 100.0 > factor * max(ref_h[idx], 2.4))
            return np.array(out, bool)
        all_chain_d = np.concatenate([cd for _, cd, _ in chains])
        ref = np.concatenate([face_d, all_chain_d])
        ref_h = np.concatenate([face_h, np.full(len(all_chain_d), CHAIN_SPACING)])
        mid = mid[drop_near(mid, ref, ref_h, 1.1)]
        # the mid set must not intrude into the face domain at all
        pm = self.surface_along(mid)
        mid = mid[~in_face(pm[:, 0], pm[:, 1], -2.5) | (pm[:, 2] < -40)]
        ref = np.concatenate([ref, mid])
        ref_h = np.concatenate([ref_h, np.full(len(mid), 2.6)])
        coarse = coarse[drop_near(coarse, ref, ref_h, 1.5)]
        pc = self.surface_along(coarse)
        coarse = coarse[~in_face(pc[:, 0], pc[:, 1], -4) | (pc[:, 2] < -45)]
        # the neck: rays from the star run almost along its wall, so direction samples land 5-12 mm apart
        # vertically there (the neck bulge's flanks showed as vertical ribs). Replace them by rings.
        neck_d = self.neck_ring_dirs(*NECK_RINGS)
        from mathutils.kdtree import KDTree
        ring_p = self.surface_along(neck_d)
        kd_r = KDTree(len(ring_p))
        for i, v in enumerate(ring_p):
            kd_r.insert((float(v[0]), float(v[1]), float(v[2])), i)
        kd_r.balance()

        def clear_of_rings(dirs_, gap):
            ps = self.surface_along(dirs_)
            return np.array([kd_r.find((float(p[0]), float(p[1]), float(p[2])))[2] > gap for p in ps], bool)
        mid = np.vstack([mid[clear_of_rings(mid, 2.6)], neck_d])
        coarse = coarse[clear_of_rings(coarse, 4.5)]
        # never too close to the back pole (fan-closed later)
        coarse = coarse[coarse[:, 2] > -0.985]
        mid = mid[mid[:, 2] > -0.985]

        dirs = [face_d, mid, coarse]
        edges = []
        chain_index = {}
        base = sum(len(a) for a in dirs)
        for name, cd, closed in chains:
            idx = list(range(base, base + len(cd)))
            chain_index[name] = idx
            n = len(idx)
            for k in range(n - (0 if closed else 1)):
                edges.append((idx[k], idx[(k + 1) % n]))
            dirs.append(cd)
            base += len(cd)
        D = np.concatenate(dirs)
        self.note(f'samples: face {len(face_d)}, mid {len(mid)}, coarse {len(coarse)}, chains {sum(len(c[1]) for c in chains)}')

        from mathutils import Vector
        from mathutils.geometry import delaunay_2d_cdt
        st = stereo(D)
        vin = [Vector((float(a), float(b))) for a, b in st]
        vout, eout, fout, orig_v, orig_e, orig_f = delaunay_2d_cdt(vin, edges, [], 0, 1e-9)
        self.note(f'CDT: {len(vin)} in -> {len(vout)} verts, {len(fout)} tris ({time.time() - t0:.1f}s)')
        st_out = np.array([[v.x, v.y] for v in vout])
        # map input -> output index
        in2out = np.full(len(vin), -1)
        for oi, ol in enumerate(orig_v):
            for ii in ol:
                in2out[ii] = oi
        assert (in2out >= 0).all(), 'CDT merged/dropped input vertices'
        faces = np.array([f for f in fout if len(f) == 3], dtype=np.int64)
        # close the back pole: fan from a pole vertex to the hull boundary
        e2c = {}
        for f in faces:
            for k in range(3):
                a, b = int(f[k]), int(f[(k + 1) % 3])
                e2c[(a, b)] = e2c.get((a, b), 0) + 1
        boundary = [(a, b) for (a, b) in e2c if (b, a) not in e2c]
        pole = len(st_out)
        faces = np.vstack([faces, np.array([(b, a, pole) for (a, b) in boundary], dtype=np.int64)])
        dirs_out = inv_stereo(st_out)
        dirs_out = np.vstack([dirs_out, [[0.0, 0.0, -1.0]]])
        chains_out = {k: [int(in2out[i]) for i in v] for k, v in chain_index.items()}
        # delete triangles inside the eye openings
        cen = st_out.tolist() + [[1e6, 1e6]]
        cen = np.array(cen)
        tri_c = cen[faces].mean(1)
        drop = np.zeros(len(faces), bool)
        for name in ('fissure_L', 'fissure_R'):
            poly = st_out[chains_out[name]]
            drop |= point_in_poly(tri_c[:, 0], tri_c[:, 1], poly)
        faces = faces[~drop]
        self.note(f'eye openings cut: {int(drop.sum())} triangles removed')
        self.dirs = dirs_out
        self.faces = faces
        self.chains = chains_out
        self.fis_px = {s: fis[s][1] for s in (1, -1)}
        self.lip_px = lip_px

    def neck_ring_dirs(self, y_lo, y_hi, step, max_az):
        """Directions (from the star) of rings around the neck ellipses (common.NECK_TOP / NECK_BASE via
        HeadParams), `step` mm apart in height and around the front and sides (azimuth < max_az deg; the
        nape, under the hood and hair, keeps the direction samples); alternate rings are staggered."""
        P = self.H.P
        top, bas = np.array(P.neck_top), np.array(P.neck_base)
        p0, p1 = bas[:3], top[:3]
        phis = np.radians(np.linspace(-max_az, max_az, 3000))
        sp = np.full_like(phis, step)
        out = []
        for i, y in enumerate(np.arange(y_hi, y_lo - 1e-6, -step)):
            f = (y - p0[1]) / (p1[1] - p0[1])
            c = p0 + f * (p1 - p0)
            ax_ = bas[3] + (top[3] - bas[3]) * f
            az_ = bas[4] + (top[4] - bas[4]) * f
            # round 13: the front half is smaller under the jaw (RadialHead.neck_recede). Aimed at the old front, the
            # grazing rays landed up to 65 mm too high, beyond the re-aim's reach: whole rings dropped, the throat
            # was bridged by 100 mm triangles
            # (over the front of the throat only, RadialHead.neck_spread: by the direction of the receded point)
            D_ = float(self.H.neck_recede(np.array(y)))
            az0 = az_
            for _ in range(3):
                az_ = np.where(np.cos(phis) > 0.0, np.maximum(az0 - D_ * self.H.neck_spread(
                    ax_ * np.sin(phis), az_ * np.cos(phis)), 8.0), az0)
            pts = np.stack([c[0] + ax_ * np.sin(phis), np.full_like(phis, y), c[2] + az_ * np.cos(phis)], -1)
            seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
            u = np.concatenate([[0.0], np.cumsum(seg / sp[1:])])
            take = np.searchsorted(u, np.arange(int(u[-1])) + 0.5 * (i % 2))
            out.append(pts[np.clip(take, 0, len(pts) - 1)])
        T = np.vstack(out)
        y_t = T[:, 1].copy()
        # the rays graze the wall: a target off the true surface by 1 mm lands several mm higher or lower.
        # Re-aim each ray until its surface point sits at the ring's height (exact, evenly spaced rings)
        aim = T.copy()
        for _ in range(8):
            d = aim - self.S
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            hit = self.surface_along(d)
            aim[:, 1] += np.clip(y_t - hit[:, 1], -6.0, 6.0)
        ok = np.abs(hit[:, 1] - y_t) < 0.4               # where the surface is no wall (under the jaw) keep none
        d = aim[ok] - self.S
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    # ------------------------------------------------------------------ surface + margins
    def build_vertices(self):
        t0 = time.time()
        V = self.surface_along(self.dirs)
        # the neck's widening between the hood rim and the tee collar (HeadParams.neck_bulge) is a smooth
        # sideways displacement of the vertices, not part of the radial solid (see RadialHead.neck_bulge_offset)
        V[:, 0] += self.H.neck_bulge_offset(V)
        # round 13: below the cervical point the throat comes forward again to the tee collar (hidden from the star
        # in the solid: see HeadParams.neck_front_recede)
        V[:, 2] += self.H.neck_front_restore(V)
        # chains: exact traced positions (they are on the surface already, up to bisection noise)
        self.V = V
        # orientation check (outward normals)
        tri = V[self.faces]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        out = np.sum(n * (tri.mean(1) - self.S), 1)
        if (out < 0).mean() > 0.5:
            self.faces = self.faces[:, ::-1]
        self.note(f'surface: {len(V)} verts ({time.time() - t0:.1f}s); outward ok {(out > 0).mean():.3f}')

    def add_lid_margins(self):
        """Inner loops on the eyeball for both eye openings + the strip of quads to them.

        Along the upper lid and in the corners the traced outline is where the photo shows the eyeball end,
        i.e. the margin's inner edge as seen from the camera. There each inner vertex lies on the camera ray
        through its outline vertex, where that ray meets the eyeball (tucked 0.25 mm in): from the photo
        camera the strip is edge-on and the eyeball shows right up to the outline. (Sliding the inner edge
        toward the opening's centre everywhere laid the strip over the opening's corners: pink lid tissue
        where the photo shows white sclera.) Where the outline lies beyond the eyeball's silhouette (the
        outer canthi) the inner vertex goes to the eyeball point nearest the ray. Along the middle of the
        lower lid the photo's outline is the margin's skin edge: its wet margin shows inside it as a light
        1-2 px line, so there the inner edge slides LID_MARGIN_SLIDE toward the opening's centre."""
        V = list(self.V)
        faces = [tuple(f) for f in self.faces]
        self.margin = {}
        r_in = self.H.P.eyeball_r + LID_MARGIN_INNER
        try:                          # the real eyeball surface (corneal bulge) from eyes.py
            import eyes as EY
            surf = lambda th: EY.surface_radius(th) * 1000.0  # noqa: E731
            surf(np.array([0.0]))     # fail here (not mid-loop) if eyes.surface_radius is gone or broken
        except Exception as e:        # degraded: the margins hug a plain sphere and the cornea can poke through
            C.degraded('head', f'eyes.surface_radius unavailable: lid margins hug a {r_in:.2f} mm sphere '
                               '(no corneal bulge)', e)
            surf = None
        cam = self.F.char_to_canon(C.CAM_CHAR)[0]
        for side, name in ((1, 'fissure_L'), (-1, 'fissure_R')):
            loop = self.chains[name]
            ec = self.H.eye_center(side)
            gaze = self.F.dir_char_to_canon(self.spec['gaze_L' if side > 0 else 'gaze_R'])[0]
            gaze /= np.linalg.norm(gaze)
            pts = np.array([V[i] for i in loop])
            # orientation: make the loop CCW as seen from the front (+z) so the strip faces inward
            area = 0.0
            for k in range(len(pts)):
                a, b = pts[k], pts[(k + 1) % len(pts)]
                area += a[0] * b[1] - b[0] * a[1]

            def eye_r(q):
                v = q - ec
                n = np.linalg.norm(v, axis=-1)
                th = np.arccos(np.clip((v / n[..., None]) @ gaze, -1, 1))
                return n, (surf(th) if surf is not None else np.full_like(n, r_in))
            # lower-lid weight: 1 along the middle of the lower lid, 0 on the upper lid and at the canthi
            rel = pts - ec
            lx = rel[:, 0]
            n_loop = len(pts)
            i0, i1 = int(np.argmin(lx)), int(np.argmax(lx))
            seq_a = [(i0 + k) % n_loop for k in range((i1 - i0) % n_loop + 1)]
            seq_b = [(i1 + k) % n_loop for k in range((i0 - i1) % n_loop + 1)]
            lo_seq = seq_a if np.mean(rel[seq_a, 1]) < np.mean(rel[seq_b, 1]) else seq_b
            w_lower = np.zeros(n_loop)
            tl = (lx[lo_seq] - lx.min()) / max(lx.max() - lx.min(), 1e-6)
            w_lower[lo_seq] = C.smoothstep(0.06, 0.22, tl) * C.smoothstep(0.94, 0.78, tl)
            cen = pts.mean(0)
            cdir = (cen - ec) / np.linalg.norm(cen - ec)
            inner = []
            for k_v, p in enumerate(pts):
                ray = p - cam
                ray /= np.linalg.norm(ray)
                ts = np.arange(0.0, 9.0, 0.05)
                q = p + ray * ts[:, None]
                n, rs = eye_r(q)
                ins = np.where(n < rs)[0]
                if len(ins):
                    lo, hi = ts[max(ins[0] - 1, 0)], ts[ins[0]]
                    for _ in range(30):
                        mid = 0.5 * (lo + hi)
                        nm, rm = eye_r(p + ray * mid)
                        lo, hi = (lo, mid) if nm < rm else (mid, hi)
                    v = p + ray * hi - ec
                else:                     # the ray passes beside the eyeball: its nearest point
                    t = float((ec - p) @ ray)
                    v = p + ray * t - ec
                v /= np.linalg.norm(v)
                if w_lower[k_v] > 0:      # lower lid: slide from the skin vertex toward the opening's centre
                    vs = (p - ec) / np.linalg.norm(p - ec)
                    w = cdir - vs * (cdir @ vs)
                    if np.linalg.norm(w) > 1e-9:
                        w /= np.linalg.norm(w)
                        ang = LID_MARGIN_SLIDE / r_in
                        vs = vs * math.cos(ang) + w * math.sin(ang)
                    v = (1 - w_lower[k_v]) * v + w_lower[k_v] * vs
                    v /= np.linalg.norm(v)
                # tuck the margin's inner edge 0.25 mm into the eye surface: no gap
                inner.append(ec + v * (float(eye_r(ec + v)[1]) - 0.25))
            base = len(V)
            V.extend(inner)
            idx_in = list(range(base, base + len(inner)))
            n = len(loop)
            for k in range(n):
                a, b = loop[k], loop[(k + 1) % n]
                ai, bi = idx_in[k], idx_in[(k + 1) % n]
                faces.append((a, b, bi, ai) if area > 0 else (b, a, ai, bi))
            self.margin[name] = idx_in
        self.V = np.array(V)
        self.faces = faces
        # verify strip orientation by the normal pointing away from the eyeball centre-ish /toward camera
        self.note(f'lid margins: {sum(len(v) for v in self.margin.values())} inner verts')

    # ------------------------------------------------------------------ photo fit
    def fit_to_photo(self, iters=8):
        """RBF warp across the view rays so the posed mesh's landmarks land on the photo's."""
        L = self.L
        F = self.F
        fixed = set()
        for k in ('fissure_L', 'fissure_R', 'lip'):
            fixed.update(self.chains[k])
        for k in self.margin.values():
            fixed.update(k)
        targets = []   # (vertex index or None, target pixel)
        V = self.V

        def nearest_vertex_to_pixel(px, region=None):
            uv, _ = C.project(F.canon_to_char(V))
            d = np.linalg.norm(uv - np.asarray(px), axis=1)
            # prefer front-facing vertices: depth smaller than the median near the pixel
            if region is not None:
                d = np.where(region, d, 1e9)
            return int(np.argmin(d))

        n = L['nose']
        m = HS.photo_mouth_thinning(L)       # the lips a little less thick: the thinned mouth's vermilion borders
        ch = L['chin']
        canon = V
        front = canon[:, 2] > -40
        pts = [('tip', n['tip']), ('sub', n['subnasale']), ('alR', n['alar_outer_R']), ('alL', n['alar_outer_L']),
               ('abR', n['alar_base_R']), ('abL', n['alar_base_L']), ('nosR', n['nostril_R']), ('nosL', n['nostril_L']),
               ('dorsum', n['dorsum_mid']), ('ment', ch['menton']), ('pog', ch['pogonion']), ('mlab', ch['mentolabial'])]
        for i, p in enumerate(m.upper[1:-1]):
            pts.append((f'uv{i}', p))
        for i, p in enumerate(m.lower[1:-1]):
            pts.append((f'lv{i}', p))
        # correspondences: the generic model's own anatomical points (from HeadParams), not
        # whatever happens to lie under the photo pixel
        P = self.H.P
        ax = P.alar_x + P.alar_r[0] * 0.92
        canon_pts = {
            'tip': (P.nose_x, -29.5), 'sub': (0.0, P.muz_y[0]), 'alR': (-ax, P.alar_y), 'alL': (ax, P.alar_y),
            'abR': (-(P.alar_x - 1.0), P.alar_y - 6.6), 'abL': (P.alar_x - 1.0, P.alar_y - 6.6),
            'nosR': (-P.nostril_x, P.nostril_y), 'nosL': (P.nostril_x, P.nostril_y), 'dorsum': (0.0, -14.9),
            'ment': (0.0, -116.0), 'pog': (0.0, -100.6), 'mlab': (0.0, -86.6),
        }
        for i, q in enumerate(self.H.mouth_thin().upper[1:-1]):
            canon_pts[f'uv{i}'] = tuple(q)
        for i, q in enumerate(self.H.mouth_thin().lower[1:-1]):
            canon_pts[f'lv{i}'] = tuple(q)
        anchor = {}
        Vf = V[:, :2]
        for name, px in pts:
            cx, cy = canon_pts[name]
            # nearest front-facing vertex to the generic anatomical point
            dd = np.hypot(Vf[:, 0] - cx, Vf[:, 1] - cy) + np.where(V[:, 2] > -30, 0, 1e9)
            vi = int(np.argmin(dd))
            if vi in fixed:
                continue
            anchor[name] = (vi, np.asarray(px, float))
        # silhouette (face outline) constraints: rows of the photo outline
        sil = []
        for side, key in ((-1, 'R'), (1, 'L')):
            for px in L['face_outline'][key]:
                if px[1] < 745 or px[1] > 905:
                    continue
                sil.append((side, np.asarray(px, float)))
        self.note(f'fit: {len(anchor)} point landmarks, {len(sil)} silhouette rows, {len(fixed)} fixed verts')
        fixed_idx = np.array(sorted(fixed))
        report = []
        for it in range(iters):
            X = F.canon_to_char(V)
            uv, depth = C.project(X)
            src, disp, sig = [], [], []
            for name, (vi, px) in anchor.items():
                d_px = px - uv[vi]
                src.append(V[vi]); sig.append(5.5)
                disp.append(self._pixel_disp_to_canon(X[vi], d_px, depth[vi]))
            nrm = self._vertex_normals(V)
            sil_res = []
            for side, px in sil:
                band = ((np.abs(uv[:, 1] - px[1]) < 2.0) & (V[:, 2] > -78) & (V[:, 2] < -15) & (V[:, 1] > -108)
                        & (V[:, 1] < -25) & (nrm[:, 0] * side > 0.6))
                if not band.any():
                    continue
                cand = np.where(band)[0]
                vi = cand[np.argmax(uv[cand, 0] * side)]
                d_px = np.array([px[0] - uv[vi, 0], 0.0])
                sil_res.append(abs(d_px[0]))
                src.append(V[vi]); sig.append(15.0)
                disp.append(self._pixel_disp_to_canon(X[vi], d_px, depth[vi]))
            # pins: chains and lid margins stay where the photo put them
            for vi in fixed_idx[::3]:
                src.append(V[vi]); sig.append(2.5)
                disp.append(np.zeros(3))
            src, disp, sig = np.array(src), np.array(disp), np.array(sig)
            mag = np.linalg.norm(disp, axis=1, keepdims=True)
            disp = disp * np.minimum(1.0, 3.0 / np.maximum(mag, 1e-9))          # <= 3 mm per step
            res_pts = np.linalg.norm([px - uv[vi] for vi, px in anchor.values()], axis=1)
            report.append(f'iter {it}: landmark px mean {res_pts.mean():.2f} max {res_pts.max():.2f}; '
                          f'silhouette px mean {np.mean(sil_res) if sil_res else 0:.2f} max {np.max(sil_res) if sil_res else 0:.2f}')
            field = self._shepard(src, disp, sig, V)
            fade = np.clip((V[:, 2] + 125.0) / 85.0, 0, 1)
            fade = fade * fade * (3 - 2 * fade)
            field *= fade[:, None]
            field[fixed_idx] = 0.0
            V = V + field
            self.V = V
        for r in report:
            self.note('fit ' + r)
        X = F.canon_to_char(V)
        uv, _ = C.project(X)
        errs = {name: float(np.linalg.norm(uv[vi] - px)) for name, (vi, px) in anchor.items()}
        self.fit_errors = errs
        self.note('fit residual px: ' + ', '.join(f'{k} {v:.1f}' for k, v in errs.items()))

    # ------------------------------------------------------------------ neck outline beside the jaw
    def silhouette_rows(self, V, rows):
        """Outermost photo x of the posed mesh per photo row (pixel centre v = row + 0.5), from the projected
        edges: (u_left, u_right, canonical y at each, depth at each) per row; NaN where no edge spans it."""
        X = self.F.canon_to_char(V)
        uv, depth = C.project(X)
        e = []
        for f in self.faces:
            for k in range(len(f)):
                e.append((f[k], f[(k + 1) % len(f)]))
        e = np.unique(np.sort(np.array(e), 1), axis=0)
        a, b = e[:, 0], e[:, 1]
        out = np.full((len(rows), 2, 3), np.nan)
        for i, r in enumerate(rows):
            vc = r + 0.5
            va, vb = uv[a, 1], uv[b, 1]
            m = (np.minimum(va, vb) <= vc) & (np.maximum(va, vb) > vc)
            if not m.any():
                continue
            t = (vc - va[m]) / (vb[m] - va[m])
            u = uv[a[m], 0] + t * (uv[b[m], 0] - uv[a[m], 0])
            y = V[a[m], 1] + t * (V[b[m], 1] - V[a[m], 1])
            dep = depth[a[m]] + t * (depth[b[m]] - depth[a[m]])
            for j, k in enumerate((int(np.argmin(u)), int(np.argmax(u)))):
                out[i, j] = (u[k], y[k], dep[k])
        return out

    def fit_neck_outline(self, iters=8):
        """Widen the neck's sides where the photo shows neck skin beside the jaw (round 2, first-impression-1).

        Below the ear lobes (photo rows ~850-930) the photo's skin outline is the side of the neck behind the
        jaw, nearly vertical, while the head's silhouette followed the jaw's curve inward: up to 9 px (~5 mm)
        inside it on both sides. The hair shell's matte cuts there (it is skin in the photo), so the background
        showed through a slit between the hair and the neck. Per photo row in NECK_FIT_ROWS the deficit between
        the head's projected outline and the photo's skin outline (masks/skin.png) becomes a sideways widening
        of the neck: proportional to the vertex's offset from the neck's axis (the back and front midlines stay),
        only behind NECK_FIT_Z (the jaw, the face outline and every fitted landmark stay where the fit put them)
        and fading out below NECK_FIT_Y_TAPER (the hood rim and the tee collar, fitted to this neck at build
        time). Each pass adds a smooth increment - the deficit profile is extended NECK_FIT_ONSET mm up behind
        the jaw, smoothed over NECK_FIT_SMOOTH mm of height and then over the mesh (Laplacian) - so the widening
        has no shelf where it starts or where it meets the jaw; the passes converge on the outline. Only widens."""
        skin = C.read_mask('skin') > 0.5
        V = self.V.copy()
        P = self.H.P
        top, bas = np.array(P.neck_top), np.array(P.neck_base)
        axis_x = top[0]
        half_w = 0.5 * (top[3] + bas[3])
        wz = C.smoothstep(NECK_FIT_Z[0], NECK_FIT_Z[1], V[:, 2])
        wy = C.smoothstep(NECK_FIT_Y_TAPER[1], NECK_FIT_Y_TAPER[0], V[:, 1])
        # vertex adjacency (for the Laplacian smoothing of each increment)
        e = []
        for f in self.faces:
            for k in range(len(f)):
                e.append((f[k], f[(k + 1) % len(f)]))
        e = np.unique(np.sort(np.array(e), 1), axis=0)
        deg = np.bincount(e.ravel(), minlength=len(V)).astype(float)

        def smooth(d, n=6):
            for _ in range(n):
                acc = np.zeros_like(d)
                np.add.at(acc, e[:, 0], d[e[:, 1]])
                np.add.at(acc, e[:, 1], d[e[:, 0]])
                d = 0.5 * d + 0.5 * acc / np.maximum(deg, 1.0)
            return d
        # the photo's skin outline per row (pixel edge of the outermost skin px), median over 5 rows: the mask's
        # 1-2 row notches and islands (skin seen through a gap between strands) are not the neck's outline, and
        # following them bulged the smoothed widening 2-3 px past the outline over ~20 rows
        targets = {}
        for side, (r0, r1) in NECK_FIT_ROWS.items():
            tg = []
            for r in np.arange(r0 - 8, r1 + 9):
                xs = np.where(skin[r, 380:600] if side < 0 else skin[r, 560:780])[0]
                tg.append(np.nan if not len(xs) else ((380 + xs[0]) if side < 0 else (560 + xs[-1] + 1)))
            tg = np.array(tg, float)
            pad = np.pad(tg, 2, mode='edge')
            targets[side] = np.array([np.nanmedian(pad[i:i + 5]) for i in range(len(tg))])
        yg = np.arange(-170.0, -40.0, 0.5)
        kern = np.exp(-0.5 * (np.arange(-24, 25) * 0.5 / NECK_FIT_SMOOTH) ** 2)
        kern /= kern.sum()
        total = np.zeros(len(V))
        report = []
        worst = {}
        for it in range(iters + 1):
            disp = np.zeros(len(V))
            worst = {}
            for side, (r0, r1) in NECK_FIT_ROWS.items():
                rows = np.arange(r0 - 8, r1 + 9)
                sil = self.silhouette_rows(V, rows)
                j = 0 if side < 0 else 1
                d_mm, in_px, ys = [], [], []
                for i, r in enumerate(rows):
                    if np.isnan(sil[i, j, 0]) or np.isnan(targets[side][i]):
                        continue
                    target = targets[side][i]
                    u, y, dep = sil[i, j]
                    inside = (u - target) if side < 0 else (target - u)
                    inside = inside if (r0 <= r <= r1 and inside > 0) else 0.0
                    ys.append(y)
                    in_px.append(inside)
                    d_mm.append(inside * dep / C.CAM_F_PX * 1000.0)                   # mm at the silhouette's depth
                if len(ys) < 3:
                    C.degraded('head', f'neck outline: the head has no silhouette at photo rows {r0}-{r1} '
                                       f'({"right" if side < 0 else "left"} side): not widened')
                    continue
                ys, d_mm = np.array(ys), np.array(d_mm)
                o = np.argsort(ys)
                prof = np.interp(yg, ys[o], d_mm[o], left=0.0, right=0.0)
                # the onset: above the highest deficit row the profile fades out over NECK_FIT_ONSET mm, hidden
                # behind the jaw, instead of starting where the jaw stops covering the neck
                pos = np.where(prof > 0.05)[0]
                if len(pos):
                    i_top = pos[-1]
                    fade = C.smoothstep(yg[i_top] + NECK_FIT_ONSET, yg[i_top], yg)
                    prof = np.where(yg > yg[i_top], prof[max(i_top - 2, 0):i_top + 1].max() * fade, prof)
                prof = np.convolve(np.pad(prof, 24, mode='edge'), kern, mode='valid')
                D = np.interp(V[:, 1], yg, prof)
                s_ = np.clip((V[:, 0] - axis_x) * side / half_w, 0.0, 1.0)
                disp += side * D * s_ * wz * wy
                worst[side] = float(max(in_px))
            if it == iters:
                break
            disp = smooth(disp)
            V[:, 0] += disp
            total += disp
            report.append(', '.join(f'{"L" if s_ > 0 else "R"} {w:.1f}' for s_, w in worst.items()))
        self.V = V
        self.neck_outline_mm = float(np.abs(total).max())
        self.note(f'neck outline beside the jaw: widened by up to {self.neck_outline_mm:.2f} mm '
                  f'(largest deficit px per pass: {" | ".join(report)}; left after: '
                  f'{", ".join(f"{chr(76) if s_ > 0 else chr(82)} {w:.1f} px" for s_, w in worst.items())})')

    @staticmethod
    def _shepard(src, val, sig, query, far=2.2):
        """Normalised Gaussian blend of the constraint displacements (never overshoots); a
        constant zero-weight term makes the field fade to 0 beyond ~far*sigma of any source."""
        out = np.zeros((len(query), 3))
        eps = np.exp(-0.5 * far * far)
        for k in range(0, len(query), 3000):
            q = query[k:k + 3000]
            d2 = np.sum((q[:, None, :] - src[None, :, :]) ** 2, -1)
            w = np.exp(-d2 / (2 * sig[None, :] ** 2))
            out[k:k + 3000] = (w @ val) / (w.sum(1, keepdims=True) + eps)
        return out

    @staticmethod
    def _pixel_disp_to_canon(Xchar, d_px, depth_m):
        # a pixel step at this depth = depth/f metres across the view; move perpendicular to the ray
        right = C.CAM_ROT @ np.array([1.0, 0, 0])
        up = C.CAM_ROT @ np.array([0, 1.0, 0])
        dX = (d_px[0] * right - d_px[1] * up) * depth_m / C.CAM_F_PX
        # char metres -> canonical mm (directions)
        h = np.array([dX[0], dX[2], -dX[1]]) * 1000.0
        return h @ R_POSE

    @staticmethod
    def _rbf(src, val, query, sigma):
        """Gaussian RBF interpolation with a linear-free kernel (zero far away)."""
        d2 = np.sum((src[:, None, :] - src[None, :, :]) ** 2, -1)
        K = np.exp(-d2 / (2 * sigma ** 2)) + 1e-6 * np.eye(len(src))
        w = np.linalg.solve(K, val)
        out = np.zeros((len(query), 3))
        for k in range(0, len(query), 4000):
            q = query[k:k + 4000]
            dq = np.sum((q[:, None, :] - src[None, :, :]) ** 2, -1)
            out[k:k + 4000] = np.exp(-dq / (2 * sigma ** 2)) @ w
        return out

    def _vertex_normals(self, V):
        f = np.array([t for t in self.faces if len(t) == 3])
        n = np.zeros_like(V)
        fn = np.cross(V[f[:, 1]] - V[f[:, 0]], V[f[:, 2]] - V[f[:, 0]])
        for k in range(3):
            np.add.at(n, f[:, k], fn)
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)

    # ------------------------------------------------------------------ blink
    def blink_offsets(self, side):
        """Shape-key displacement (canonical mm) closing one eye."""
        name = 'fissure_L' if side > 0 else 'fissure_R'
        ec = self.H.eye_center(side)
        V = self.V
        loop = self.chains[name]
        inner = self.margin[name]
        rel = V - ec
        # eye-local angles: horizontal position x (mm), elevation phi in the y-z plane
        phi = np.arctan2(rel[:, 1], rel[:, 2])
        x = rel[:, 0]
        lp = V[loop] - ec
        lphi = np.arctan2(lp[:, 1], lp[:, 2])
        lx = lp[:, 0]
        # split the loop into upper and lower margins at the canthi (min / max x)
        i0, i1 = int(np.argmin(lx)), int(np.argmax(lx))
        n = len(loop)
        seq_a = [(i0 + k) % n for k in range((i1 - i0) % n + 1)]
        seq_b = [(i1 + k) % n for k in range((i0 - i1) % n + 1)]
        up_seq, lo_seq = (seq_a, seq_b) if np.mean(lphi[seq_a]) > np.mean(lphi[seq_b]) else (seq_b, seq_a)

        def margin_curve(seq):
            xs, ps = lx[seq], lphi[seq]
            o = np.argsort(xs)
            return xs[o], ps[o]
        ux, up_ = margin_curve(up_seq)
        bx, bp = margin_curve(lo_seq)
        xmin, xmax = lx.min(), lx.max()
        xc = np.clip(x, xmin, xmax)
        phi_up = np.interp(xc, ux, up_)
        phi_lo = np.interp(xc, bx, bp)
        gap = np.clip(phi_up - phi_lo, 0, None)
        phi_close = phi_lo + BLINK_CLOSE_FRAC * gap
        # horizontal fall-off beyond the canthi (~4 mm)
        hfall = np.clip(1.0 - np.maximum(xmin - x, x - xmax).clip(0) / 4.0, 0, 1)
        dist = np.linalg.norm(rel, axis=1)
        near = (dist < 23.0) & (rel[:, 2] > -6.0)
        # upper lid: rigid to LID_RIGID_MM above the margin, fading to 0 LID_CREASE_GAP_MM below the photo's crease
        # row (per column; within LID_TOP_MM): the crease stays where it is, as on a real lid (with a fixed
        # 1 -> 4 mm falloff Kyle's low creases were dragged down into a fold line over the closed lid, and the skin
        # texture had to flatten them)
        above = (phi - phi_up) * dist                  # arc distance above the upper margin (mm)
        cx_, carc = self.crease_arc(side, ux, up_)
        top = np.clip(np.interp(xc, cx_, carc) - LID_CREASE_GAP_MM, *LID_TOP_MM)
        w_up = self.lid_weight(above, top)
        if side not in getattr(self, 'lid_top', {}):
            self.lid_top = getattr(self, 'lid_top', {})
            mid_ = np.abs(cx_ - 0.5 * (xmin + xmax)) < 0.35 * (xmax - xmin)
            self.lid_top[side] = (cx_, carc)
            self.note(f'eye {side:+d}: crease {carc[mid_].min():.2f}-{carc[mid_].max():.2f} mm above the upper margin '
                      f'(central lid): the upper lid falls off from {LID_RIGID_MM} mm to '
                      f'{max(carc[mid_].min() - LID_CREASE_GAP_MM, LID_TOP_MM[0]):.2f}-'
                      f'{min(carc[mid_].max() - LID_CREASE_GAP_MM, LID_TOP_MM[1]):.2f} mm')
        below = (phi_lo - phi) * dist
        w_lo = np.where(below >= -0.05, np.clip(1.0 - (below - 1.0) / 5.0, 0, 1), 0.0)
        w_lo = w_lo * w_lo * (3 - 2 * w_lo)
        dphi = np.zeros(len(V))
        is_up = phi >= 0.5 * (phi_up + phi_lo)
        dphi = np.where(is_up, -(phi_up - phi_close) * w_up, (phi_close - phi_lo) * w_lo) * hfall * near
        # margin loops: the inner (eyeball-side) vertices turn with their skin vertex, and closed they reach
        # MARGIN_SEAL past the seam, so the two lids' margin strips overlap behind it (the strips are edge-on
        # to the photo camera; closing, the gaps between the two lids' straight polyline segments near the
        # canthi showed the eyeball)
        seal = math.radians(MARGIN_SEAL_DEG)
        for k, vi in enumerate(inner):
            sv = loop[k]
            target = phi_close[sv] - seal if is_up[sv] else phi_close[sv] + seal
            dphi[vi] = (target - phi[vi]) * hfall[sv] * near[sv]
        # rotate about the eye's horizontal axis (canonical x through the eye centre): a rotation that
        # changes phi by +d keeps the distance from the eye centre (the lid slides over the eyeball)
        r_yz = np.hypot(rel[:, 1], rel[:, 2])
        r_t = self.H.P.lid_r + 0.12
        k_full = np.clip(np.abs(dphi) / np.maximum(np.abs(phi_up - phi_close), 1e-6), 0, 1) * is_up

        def rotated(frac):
            new = np.stack([rel[:, 0], r_yz * np.sin(phi + frac * dphi), r_yz * np.cos(phi + frac * dphi)], -1)
            # the skin that slides over the eye hugs the lid sphere (no bulge from brow skin folding down)
            r3 = np.linalg.norm(new, axis=1)
            k = k_full * frac * (r3 > r_t)
            return new * ((r3 + (r_t - r3) * k) / np.maximum(r3, 1e-9))[:, None]
        closed = rotated(1.0)
        half = rotated(0.5)
        off = closed - rel
        # a morph target moves in a straight line: halfway it would cut the chord through the cornea.
        # 'mid' corrects the halfway pose back onto the arc; the viewer weights it 4w(1-w)
        mid = half - 0.5 * (rel + closed)
        off[~near] = 0.0
        mid[~near] = 0.0
        off += self._corner_seam(rel, off, loop, inner, up_seq, lo_seq, lx, xmin, xmax, is_up, above, below,
                                 near & (hfall > 0), up_fall=np.minimum(CORNER_SKIN_FALL, top))
        self.blink_mid = getattr(self, 'blink_mid', {})
        self.blink_mid[side] = mid
        return off

    @staticmethod
    def _corner_seam(rel, off, loop, inner, up_seq, lo_seq, lx, xmin, xmax, is_up, above, below, mask,
                     up_fall=CORNER_SKIN_FALL):
        """Extra closed-pose displacement that closes the seam near the canthi (round 2, plausibility-7).

        Both margins close to the same elevation phi_close, but near the canthi the lower margin lies further
        from the eye's horizontal axis than the upper one (the canthi sit outside the eyeball's silhouette),
        so at the same phi it ends up lower and further forward: a 0.5-0.8 mm gap opened along the last
        3-7 mm of each seam, and the lower margin strip (the seal behind the seam, textured with the pale wet
        line) showed through it as pale flaps at both corners; at the outer corner the lower lid's edge also
        stood in front of the lash roots (the notch in the closed lash line). Within CORNER_SEAM[0] mm of a
        canthus both closed margins move to their common mid-line (fading out by CORNER_SEAM[1] mm), the lid
        skin within CORNER_SKIN_FALL mm of the margin moves with them, and the inner (eyeball-side) margin
        vertices follow their skin vertex at their own distance from the eye centre. Linear in the blink
        weight: the arc correctives ('mid') are unchanged. Elsewhere the blink is untouched."""
        loop = np.asarray(loop)
        P1 = rel + off                                   # closed pose, eye-local (mm)

        def curve(seq):
            idx = loop[np.asarray(seq)]
            o = np.argsort(P1[idx, 0])
            return P1[idx[o]]
        U, L = curve(up_seq), curve(lo_seq)

        def at(Q, xq):
            return np.stack([np.interp(xq, Q[:, 0], Q[:, k]) for k in range(3)], -1)
        x_c = np.clip(P1[:, 0], max(U[0, 0], L[0, 0]), min(U[-1, 0], L[-1, 0]))
        S = 0.5 * (at(U, x_c) + at(L, x_c))
        dc = np.minimum(rel[:, 0] - xmin, xmax - rel[:, 0])          # rest distance from the nearer canthus
        t = 1.0 - C.smoothstep(CORNER_SEAM[0], CORNER_SEAM[1], dc)
        d_up = (S - at(U, x_c)) * t[:, None]
        d_lo = (S - at(L, x_c)) * t[:, None]
        f_up = 1.0 - C.smoothstep(0.0, up_fall, np.maximum(above, 0.0))      # (never past the crease: up_fall)
        f_lo = 1.0 - C.smoothstep(0.0, CORNER_SKIN_FALL, np.maximum(below, 0.0))
        corr = np.where(is_up[:, None], d_up * f_up[:, None], d_lo * f_lo[:, None]) * mask[:, None]
        # the margin's own vertices: exactly onto the mid-line (their 'above' / 'below' is ~0 anyway)
        for k, sv in enumerate(loop):
            corr[sv] = (d_up[sv] if is_up[sv] else d_lo[sv]) * mask[sv]
        # inner margin vertices: their skin vertex's correction, kept at their closed distance from the eye centre
        for k, vi in enumerate(inner):
            p = P1[vi] + corr[loop[k]]
            corr[vi] = p * (np.linalg.norm(P1[vi]) / max(np.linalg.norm(p), 1e-9)) - P1[vi]
        return corr

    # ------------------------------------------------------------------ ears
    def build_ears(self):
        """Two parametric ear shells (canonical mm) placed from the photo.

        The photo shows only the lower ears (hair covers the rest): the lobe height and the
        outer edge set the ear's vertical position and how far it stands off the head; the
        root depth (tragus ~80 mm behind the corneal plane) is anatomical. Each ear is the closed, smooth shell
        of head_shape.ear_shell (rolled rim, cranial side with the relief in reverse, root bent into the head);
        returns (canonical vertices, faces, per-loop UVs in the head texture (ear_atlas_loops), side) per ear."""
        ears = []
        self.ear_free = {}                 # side -> vertices of the free pinna (listed first, see below)
        L = self.L
        F = self.F
        depth_ear = self.spec['eye_depth'] + 0.080
        for side, key in ((-1, 'ear_R'), (1, 'ear_L')):
            e = L[key]
            outer = np.array(e['outer'], float)
            lobe_px = outer[np.argmax(outer[:, 1])]
            edge_px = outer[np.argmax(outer[:, 0] * side)]
            lobe = F.char_to_canon(C.backproject([lobe_px], [depth_ear]))[0]
            edge = F.char_to_canon(C.backproject([edge_px], [depth_ear + 0.012]))[0]
            sh = ear_mesh()
            V, Fc = sh['V'], sh['F']
            # the photo shows only the lower ear (lobe, lower helix): the fit sets the width, flare and
            # position, the height is the anatomical prior EAR_HEIGHT_MM, stretched up from the lobe
            v_lobe = float(V[:, 1].min())
            v_stretch = EAR_HEIGHT_MM / float(np.ptp(V[:, 1]))
            z_root, y_root = -80.0, lobe[1] + 28.0
            # head side at the root: march outward along +-x from inside the head
            d = np.array([[side, 0.0, 0.0]])
            o = np.array([0.0, y_root, z_root])
            xs = np.arange(30.0, 110.0, 0.25)
            pts = o + np.outer(xs, d[0])
            v = pts - self.S
            r = np.linalg.norm(v, axis=1)
            R, _ = self.H.radius(v / r[:, None])
            outside = r > R
            x_side = xs[np.argmax(outside)] * side
            stand = abs(edge[0]) - abs(x_side)                     # how far the back edge stands off

            def place(flare_deg, tilt_deg, dy, dz, scale, idx=None):
                fl, tl = math.radians(flare_deg), math.radians(tilt_deg)
                rt = np.array([x_side - side * 1.5, y_root + dy, z_root + dz])
                u0 = np.array([side * math.sin(fl), 0.0, -math.cos(fl)])
                w0 = np.array([side * math.cos(fl), 0.0, math.sin(fl)])
                v0 = np.array([0.0, 1.0, 0.0])
                vv = v0 * math.cos(tl) + u0 * math.sin(tl)
                uu = u0 * math.cos(tl) - v0 * math.sin(tl)
                # height EAR_HEIGHT_MM whatever the fitted scale (which sets width and thickness); the lobe
                # keeps its place relative to the root, the rim top rises
                Vs = V if idx is None else V[idx]
                vloc = v_lobe + (Vs[:, 1] - v_lobe) * v_stretch / scale
                P_ = rt + scale * (np.outer(Vs[:, 0], uu) + np.outer(vloc - 28.0, vv) + np.outer(Vs[:, 2], w0))
                return P_, uu, vv, w0

            # fit the ear to the photo: its rim (the rolled rim's apex, the outline seen face-on) should pass
            # through the traced visible contour, its lowest point at the lobe, its root at the face outline
            rim_idx = sh['sil']
            contour = np.vstack([outer, [e['attach_bottom']]])

            def cost(params):
                P_, *_ = place(*params, idx=rim_idx)
                uv, _ = C.project(F.canon_to_char(P_))
                dmin = np.min(np.linalg.norm(contour[:, None, :] - uv[None, :, :], axis=2), axis=1)
                lobe_err = abs(uv[:, 1].max() - contour[:, 1].max())
                # a frontal photo hardly constrains depth: without a prior the two ears drifted 22 mm
                # apart front-to-back (flare traded against dz). Keep the root near the anatomical depth.
                return float(dmin.mean() + 0.5 * lobe_err + EAR_DZ_PRIOR * params[3] ** 2
                             + EAR_FLARE_PRIOR * (params[0] - EAR_FLARE_MEAN) ** 2)
            best, best_c = (32.0, 15.0, 0.0, 0.0, 1.0), cost((32.0, 15.0, 0.0, 0.0, 1.0))
            for fl in range(16, 64, 4):
                for tl in range(0, 35, 5):
                    for dy in range(-10, 11, 2):
                        for dz in (-10, -5, 0, 5):
                            for sc in (0.9, 0.97, 1.04):
                                c_ = cost((fl, tl, dy, dz, sc))
                                if c_ < best_c:
                                    best, best_c = (fl, tl, dy, dz, sc), c_
            step = np.array([2.0, 2.5, 1.0, 2.5, 0.03])
            cur = np.array(best, float)
            for _ in range(60):          # coordinate refinement
                improved = False
                for i in range(5):
                    for sgn in (-1, 1):
                        trial = cur.copy(); trial[i] += sgn * step[i]
                        trial[0] = np.clip(trial[0], 12, 70); trial[4] = np.clip(trial[4], 0.85, 1.15)
                        c_ = cost(tuple(trial))
                        if c_ < best_c - 1e-4:
                            cur, best_c, improved = trial, c_, True
                if not improved:
                    step *= 0.5
                    if step[0] < 0.1:
                        break
            Pp, uu, vv, w0 = place(*cur)
            # the root grows out of the head: where the shell is attached (sh['attach']) its vertices are drawn in
            # along the star's rays to EAR_ATTACH_MM under the head's surface, blended (no free bump behind the
            # concha, no ledge along the face-side margin, a soft fold where the cranial side meets the head)
            d_ = Pp - self.S
            r_ = np.linalg.norm(d_, axis=1)
            R_, _ = self.H.radius(d_ / r_[:, None])
            # (the fitted head lies up to ~1.5 mm inside the analytic surface there: take its nearest vertex's offset)
            hv = self.V - self.S
            near = np.linalg.norm(self.V - Pp.mean(0), axis=1) < 45.0
            hr = np.linalg.norm(hv[near], axis=1)
            res = hr - self.H.radius(hv[near] / hr[:, None])[0]
            R_ = R_ + np.minimum(res[np.argmax((d_ / r_[:, None]) @ (hv[near] / hr[:, None]).T, axis=1)], 0.0)
            Pp = self.S + d_ * ((r_ - sh['attach'] * np.maximum(r_ - (R_ - EAR_ATTACH_MM), 0.0)) / r_)[:, None]
            # the shell is wound outward in its (u, v, w) frame; the left ear's placement mirrors it: then turn
            # every face (the enclosed volume must come out positive)
            vol = sum(float(np.dot(Pp[f[0]], np.cross(Pp[f[k]], Pp[f[k + 1]]))) for f in Fc for k in range(1, len(f) - 1))
            if vol < 0:
                Fc = [tuple(f[::-1]) for f in Fc]
                sh = dict(sh, F=Fc)
            # the hair modules read the pinna's bounds from its vertices (km_ear_vertex_ranges: the sideburns, the
            # cards kept clear beside the pinna, the ear-top patch, the shell's ear zone): the free pinna first,
            # the parts drawn into the head (attach >= 0.5) after it, outside the published range (their bounds
            # lie 3-4 mm inside the head and 3-5 mm in front of the free ear's)
            free = sh['attach'] < 0.5
            order = np.concatenate([np.where(free)[0], np.where(~free)[0]])
            inv = np.empty_like(order)
            inv[order] = np.arange(len(order))
            Pp = Pp[order]
            Fc = [tuple(int(inv[i]) for i in f) for f in Fc]
            sh = dict(sh, F=Fc, uv_isl=sh['uv_isl'][:, order], sil=inv[sh['sil']], attach=sh['attach'][order])
            self.ear_free[side] = int(free.sum())
            ears.append((Pp, Fc, ear_atlas_loops(sh, side), side))
            c_contour = best_c - EAR_DZ_PRIOR * cur[3] ** 2 - EAR_FLARE_PRIOR * (cur[0] - EAR_FLARE_MEAN) ** 2
            self.note(f'ear {key}: fit to photo contour {c_contour:.1f} px mean (+ priors {best_c - c_contour:.2f}); '
                      f'flare {cur[0]:.0f} deg, tilt {cur[1]:.0f}, '
                      f'dy {cur[2]:.1f}, dz {cur[3]:.1f}, scale {cur[4]:.2f}')
        return ears

    # ------------------------------------------------------------------ uv + groups
    UV_AXIS_Z = -85.0                  # cylinder axis (canonical x = 0, z = -85 mm), vertical
    UV_Y_RANGE = (-272.0, 106.0)       # mm, neck bottom .. above the crown

    def lid_uv_shift(self):
        """Per-vertex offset (canonical mm) added to the head's vertices before the UV projection (uv_head): the upper
        lids' moving skin takes its UVs where the CLOSED lid puts it (LID_UV_CLOSED of the way). The band between the
        margin and the crease, 1-3 mm open, covers the eye closed (5-10x): mapped by its open shape it had ~5 texels
        for the whole closed lid (streaks, no grain); mapped by its closed shape it has the closed lid's texel
        density, and the open band is compressed instead (the eye opening's UV area below it was unused). Fades out
        within LID_UV_CORNER mm of the canthi, where the two margins meet."""
        sh = np.zeros_like(self.V)
        for side in (1, -1):
            off = self.blink[side]
            ec = self.H.eye_center(side)
            lx = (self.V[self.chains['fissure_L' if side > 0 else 'fissure_R']] - ec)[:, 0]
            x = (self.V - ec)[:, 0]
            lam = LID_UV_CLOSED * C.smoothstep(*LID_UV_CORNER, np.minimum(x - lx.min(), lx.max() - x))
            up = off[:, 1] < -1e-6                       # moves down: the upper lid (and its margin strip)
            sh[up] += lam[up, None] * off[up]
        return sh

    def uv_head(self, V, faces, closed_lids=True):
        """Cylindrical UVs around the head's vertical axis: u = azimuth, v = height. Face and neck (the
        vertical, visible skin) get even texel density; the crown (under the hair) is the pinched pole.
        (A direction-from-centre map squeezed the neck sides into its bottom pole and smeared them.)
        The upper lids' moving skin is mapped by its closed shape (lid_uv_shift) when V are this head's vertices."""
        if closed_lids and getattr(self, 'blink', None) and len(V) == len(self.V):
            V = V + self.lid_uv_shift()
        u = (np.arctan2(V[:, 0], V[:, 2] - self.UV_AXIS_Z) / (2 * math.pi)) + 0.5
        y0, y1 = self.UV_Y_RANGE
        v = np.clip((V[:, 1] - y0) / (y1 - y0), 0.0, 1.0)
        v = 0.12 + 0.88 * v                     # bottom band 0..0.11 is for the ears
        loops = []
        for f in faces:
            us = [u[i] for i in f]
            if max(us) - min(us) > 0.5:
                us = [x + 1.0 if x < 0.5 else x for x in us]
            loops.extend([(us[k], v[i]) for k, i in enumerate(f)])
        return np.array(loops)

    def groups(self, X):
        """Vertex weights (character-frame positions X) for head / neck / chest."""
        em = self.spec['eye_mid']
        z = X[:, 2]
        yb = X[:, 1] - em[1]                     # + toward the back
        b = em[2] - 0.112 + 0.30 * np.clip(yb - 0.02, -0.05, 0.12)   # head/neck boundary: under the chin -> nape
        # round 13: the submental plane (y ~-118 mm, now reaching back to the cervical angle at yb ~0.045) is the
        # mandible's floor and turns with the head; the boundary passed through it (its back half took the neck's
        # weight and sheared when the head yawed). Lowered 26 mm in front of yb 0.045, back to the old one by 0.085
        # (the gonion and the neck's sides under the ears keep their weights).
        b = b - 0.026 * C.smoothstep(0.085, 0.045, yb)
        w_head = C.smoothstep(b - 0.010, b + 0.012, z)
        w_chest = C.smoothstep(em[2] - 0.170, em[2] - 0.205, z)
        w_neck = np.clip(1.0 - w_head - w_chest, 0, 1)
        return {C.BONE_HEAD: w_head, C.BONE_NECK: w_neck, C.BONE_CHEST: w_chest}

    # ------------------------------------------------------------------ all
    def run(self):
        t0 = time.time()
        self.build_topology()
        self.build_vertices()
        self.add_lid_margins()
        self.fit_to_photo()
        self.fit_neck_outline()
        self.blink = {side: self.blink_offsets(side) for side in (1, -1)}
        self.ears = self.build_ears()
        self.note(f'head built in {time.time() - t0:.1f}s')
        return self



# ============================================================================ eyelashes
# Round 4 (the user: "you forgot the eyelashes"). Round 3 drew each upper lid's lashes as 56 strands of 0.06-0.08 mm per
# 6 mm on ONE card per lid with a 0.6 root band: at the photo framing a thin lid line, at 0.30 m a fine grey comb (darkness
# without structure), no lower lashes, and a closed eye that read as a pale oval. Now:
#   * one card per lash clump (~1 mm wide, LASH_CARD_MM), each with its own root on the margin, length, direction and
#     curl: three staggered rows along each upper margin (two of clumps, a sparser back row of loose strands), one
#     sparse, irregular row of fine short lashes along the outer 78 % of each lower margin, rooted on its front edge
#     (the lash line); every card is crossed by a narrower one turned 90 deg about the lash (LASH_CROSS), so the lashes
#     show in profile too;
#   * the strands live in the alpha of lash_basecolor.png, an atlas of LASH_SLOTS slots (a card each, root at v = 0,
#     clamped): clumps of 3-5 strands 0.11-0.15 mm wide (round 5) whose roots spread 0.25-0.4 mm and gather toward the tip, thin
#     where they leave the lid (LASH_ROOT_FAT), full width over most of the lash (LASH_TAPER_POW); loose strands, fine
#     lower strands, and the closed lash line's crowded strand bases ('seam'). Full alpha inside every strand: the
#     viewer cuts at 0.5 up close and uses the mip-mapped alpha as coverage far away (web contract), so 'faint' is
#     fewer and thinner, never translucent;
#   * the closed lash line: a ribbon along each upper margin that opens only as the lid closes (_seam_ribbon).
# Matched to the photo in the viewer's lens path (the visitor's; build/lash5b/tools: addprof.py, iter.py): T = Y / Y(no
# lashes) per column at d px below the traced upper lid, per third. The photo's band is centred 1.5-2 mm below the lid
# and reaches ~3.5 mm over the outer white (outer third T 0.41 / 0.27 / 0.26 / 0.32 / 0.44 at d = 2..6, Kyle's right),
# shorter over the iris (where it stops above the catchlight, LASH_CATCH_PX) and ~1 mm at the inner third. Round 4's
# first lashes (40 deg down, 2-3 strands per clump) died by d = 3-4: a thin lid line where the visitor looks. Notes:
#   * the lashes leave the margin forward and steeply DOWN over the outer two thirds (LASH_UP_ROOT -46..-54 deg) and
#     curl up toward the tips; the outermost ones droop less (a down-flick past the outer canthus otherwise);
#   * beyond the outer canthus the photo's darkness (2-6 px) is already in the skin texture (CANTHUS_ZONE_PX): lashes
#     reaching past it doubled it into a wing (round 4's first try: lateral trim 0.5 mm, splay 40 deg, tips curling up);
#   * the lower lid's faint lash line is in the skin texture too: the lower lashes add little at that scale.
# Profiles along each margin, t = 0 at the lateral (outer) canthus .. 1 at the medial one (piecewise linear in t):
LASH_UP_LEN = ((0.0, 5.1), (0.12, 7.0), (0.32, 7.8), (0.55, 7.0), (0.75, 5.8), (0.9, 4.6), (1.0, 3.7))  # mm
LASH_UP_ROOT = ((0.0, -33.0), (0.12, -42.0), (0.25, -50.0), (0.4, -44.0), (0.6, -36.0), (0.8, -31.0), (1.0, -29.0))  # deg above fwd
LASH_UP_TIP = ((0.0, -2.0), (0.12, -6.0), (0.25, -8.0), (0.45, -2.0), (0.7, 4.0), (1.0, 10.0))  # deg above forward at the tip
LASH_UP_SPLAY = ((0.0, 22.0), (0.15, 16.0), (0.35, 6.0), (0.5, 0.0), (0.88, 0.0), (1.0, -8.0))  # deg toward the temple
LASH_UP_PITCH = ((0.0, 0.85), (0.4, 0.8), (0.75, 0.85), (1.0, 1.0))  # mm between the cards of one row
# per eye (Kyle's R = -1, L = +1), x the pitch, over t: the photo's lash bands differ (T at d = 2..5 px, outer / middle
# thirds: right 0.41-0.32 / 0.98-0.52, left 0.38-0.48 / 0.46-0.72): the right middle third is the lightest, the left
# middle one the darkest (round 5: R 0.8-1.2, L 0.88-1.25 over t; round 6: uniform, the user's dense lashes outrank the
# photo's per-third density)
LASH_UP_PITCH_EYE = {-1: ((0.0, 1.0), (1.0, 1.0)), 1: ((0.0, 1.0), (1.0, 1.0))}
# per eye (Kyle's R = -1, L = +1), x the length over t: the photo's right lash band hangs ~1 px further over the eye;
# over the left iris it ends ~5.5 px below the lid, above the catchlight (longer lashes dimmed it 167 -> 93 L)
LASH_UP_LEN_EYE = {-1: ((0.0, 1.08), (1.0, 1.08)), 1: ((0.0, 1.0), (1.0, 1.0))}
# an upper lash whose path (seen from the photo camera) comes within this many px of the eye's catchlight (landmarks
# catchlight) ends before it: the photo shows both catchlights clear (lashes over them dimmed Kyle's left one 125 -> 82)
LASH_CATCH_PX = 3.0
# per eye, (t0, t1, pitch mm): extra front-row clump cards over these parts of the lid, from their own random stream
# (tuning the rows' pitch re-drew the whole margin: its random layout moved the thirds' density as much as the change);
# the left outer third and both inner thirds read light against the photo (rows < L40 outer: photo 4.1, m5 2.6; darkest
# per column inner: R L55 / L L37 vs photo L45 / L32)
# (round 6 review: the inner end showed separate blunt clumps with white between them up close: extra cards there 0.8 mm
# apart, from their own stream, instead of 1.5)
LASH_UP_EXTRA = {-1: ((0.0, 0.3, 1.2), (0.72, 1.0, 0.8)), 1: ((0.0, 0.33, 0.8), (0.72, 1.0, 0.8))}
# per eye, over t: the share of the regular upper cards kept (own random stream): Kyle's right middle third darkens
# 0.5-1 mm below the lid where the photo shows the iris top clear (T 0.68 / 0.50 at d = 1 / 2 px vs ~1)
# (round 5: 0.65 over t 0.45-0.62 on Kyle's right; round 6: all kept, no thinned stretch in the fringe)
LASH_UP_KEEP = {-1: ((0.0, 1.0), (1.0, 1.0)), 1: ((0.0, 1.0), (1.0, 1.0))}
LASH_LEN_CLIP = (0.7, 1.15)    # the length jitter's range (x the profile): no 10 mm outliers (1.4 before)
# a few lashes of the back row stand up (their tips cross above the margin from the front: the photo's ragged top edge)
LASH_UPRIGHT = (0.0, -4.0, 40.0, 1.0)  # share of the back row's cards, root and tip angle (deg above forward), and
                                         # their blink turn (x the lid's angle: they close with the lid, not into it)
# upper rows: root mm in front of the margin's outline vertex (the roots sit on its front edge), length share, slot
# kind (None: a clump card, or loose strands with the share LASH_LOOSE), pitch factor, root angle offset (deg, + up);
# the back row is short fill, less steep (rooted at the margin's edge, steep ones ran into the closed lower lid)
LASH_UP_ROWSPEC = ((0.22, 1.0, None, 1.0, 0.0), (0.12, 0.9, None, 1.0, 0.0), (0.04, 0.6, 'loose', 1.6, 12.0))
LASH_UP_TRIM = (2.0, 1.3)      # mm of margin left bare at the lateral / medial canthus (no lashes at the lacrimal part)
LASH_LOOSE = ((0.0, 0.08), (0.7, 0.12), (1.0, 0.2))     # share of upper cards that carry loose strands, not clumps
# (round 6 review: at the inner end loose cards, 0.45 there in round 6's first build, showed as separate blunt strands up close)
LASH_LOW_LEN = ((0.0, 2.8), (0.25, 3.4), (0.5, 2.8), (0.75, 2.0))   # mm
LASH_LOW_ROOT = -24.0          # deg above forward at the root (lower lashes leave the margin forward ...
LASH_LOW_TIP = -62.0           # ... and curve down)
LASH_LOW_SPLAY = ((0.0, 25.0), (0.3, 10.0), (0.6, 0.0), (0.8, -4.0))
LASH_LOW_PITCH = ((0.0, 1.2), (0.35, 1.6), (0.6, 2.4))  # mm between lower cards (one row)
LASH_LOW_SPAN = (1.0, 0.78)    # lower lashes from this many mm off the lateral canthus to this share of the margin
LASH_LOW_FWD = 0.05            # mm in front of the lower margin's outline vertex: its front edge, the lash line (0.15 mm
LASH_LOW_IN = 0.0              # in along the margin strip, toward the eyeball, buried their first 0.1-0.3 mm in the lid)
LASH_CURL = 1.4                # the angle runs root -> tip as s ** LASH_CURL (s = 0 root .. 1 tip)
LASH_JITTER = {'upper': (4.0, 4.0, 3.0, 0.12), 'lower': (10.0, 10.0, 10.0, 0.3)}  # root / tip / splay sd (deg), length sd
# the spacing between neighbouring roots of one row, x the pitch (uniform): the lower lashes are irregular, in small
# groups and gaps (an even row of ticks of one length read as drawn on)
LASH_PITCH_JITTER = {'upper': (0.7, 1.3), 'lower': (0.4, 1.7)}
LASH_CARD_MM = {'clump': 1.0, 'loose': 0.9, 'lower': 0.8, 'seam': 1.0}   # card width at the root (mm)
LASH_TAPER = 0.25              # cards narrow by this share toward the tip
LASH_CROSS = 0.4               # the crossed card's width, share of the main card's
LASH_ROWS = (0.0, 0.08, 0.2, 0.35, 0.52, 0.7, 0.86, 1.0)    # card rows along an upper lash (0 root .. 1 tip)
LASH_LOW_ROWS = (0.0, 0.3, 0.65, 1.0)
LASH_SEED = 11
# texture atlas: LASH_SLOTS slots across LASH_TEX (w, h); per slot the strands of one card (normalised across the card,
# so they converge with its taper). A clump card holds two thin clumps (LASH_CLUMP_N strands LASH_STRAND_MM wide at the
# root, LASH_CLUMP_SPREAD apart, meeting late) and at most one loose strand
LASH_TEX = (1024, 512)
LASH_SLOTS = 16
# the seam ribbon samples the first slot; the second one only keeps the mips' neighbour solid (at the photo framing a
# ribbon segment spans ~1 px: mip level 6-7, where a slot is one texel and bilinear / trilinear filtering blends the next
# slot in: next to a clump slot the closed lash line came out at ~60 % coverage)
LASH_SLOT_KINDS = ('seam', 'seam') + ('clump',) * 8 + ('loose',) * 4 + ('lower',) * 2
# Round 5 (the user again: "make the eyelashes a little thicker", with a second photo showing a dark, full upper lash
# line): every strand ~35 % wider (round 4: clumps 0.08-0.11, loose 0.06-0.08, lower 0.04-0.055 mm) and fuller at the
# root (LASH_ROOT_FAT -0.8: a fifth of the width where the lash leaves the lid), so the lash line reads darker at the
# photo framing and the strands thicker up close; the cards' layout (rows, pitch, lengths, directions) is unchanged.
# Round 6 (the user, with a crop of the photo's eyes: "eyelashes needs to be thicker a bit ... not separate but eyelashes
# are thicker and like eyelash hair is closer"): a dense fringe, not separate spiky clumps. A card's strands fill its
# width (4-6 per group, roots spread 0.40-0.55 mm, two groups on 80 % of the cards) and stay almost parallel (they gather
# to 80 % of their spread, round 5: 50 %), 0.12-0.16 mm wide; less angle jitter between cards (LASH_JITTER), no thinned
# stretches (LASH_UP_PITCH_EYE, LASH_UP_KEEP: 1), fewer loose cards (LASH_LOOSE); the lashes ~12 % shorter and 3-4 deg
# less steep (LASH_UP_LEN, LASH_UP_ROOT) so the fringe hugs the lid rather than covering the iris's top (with a third
# more cards and 0.13-0.17 mm strands it read as heavy eyeliner at the photo framing, 2-5x the photo's darkness, and
# the eyes looked smaller than the photo's); LASH_CATCH_PX 3 (the strands now reach the card's edges). At the photo
# framing the lash line is ~1.5x darker than round 5's (lashprof min L 0.23-0.73x the photo's), as the user asked
LASH_STRAND_MM = (0.12, 0.16)
LASH_CLUMP_N = (4, 6)               # strands per clump (one fewer in each of a card's two clumps)
LASH_CLUMP_TWO = 0.8                # share of clump cards with two clumps
LASH_CLUMP_TIGHT = 0.8             # a clump gathers to this share of its root spread ...
LASH_CLUMP_MEET = (0.55, 0.85)      # ... by this share of its length
LASH_TAPER_POW = 3.0                # strand width (1 - (s / end)^p)^0.5: full over most of the lash, a pointed tip
LASH_ROOT_FAT = (-0.45, 0.3)  # strands are 1 + [0] x wider at the root, normal from s = [1] (the dense lash line)
LASH_CLUMP_SPREAD = (0.40, 0.55)    # mm across a clump's roots
LASH_LOOSE_MM = (0.09, 0.12)        # loose strands' root width
LASH_LOWER_MM = (0.05, 0.075)       # lower strands' root width
LASH_RGB = (0.0012, 0.0009, 0.0009)
LASH_TURN_R = 11.0     # mm: lashes whose root is this far from the eye's horizontal axis turn fully in a blink
LASH_TURN = -0.1       # ... by this fraction of the upper lid's angle: closed, they point forward-down (fully turned
                       # they hung down the cheek like a curtain, and their tips dipped into the lower lid; round 4's
                       # steeper roots crossed the closed lower lid at 0.25: closing, they now tip a little forward,
                       # as against the lower lid)
LASH_LOW_TURN = 1.0    # lower lashes turn with the lower lid
# the closed lash line (the 'seam' ribbon): a strip along each upper margin that has (almost) no area while the eye is
# open and opens to LASH_SEAM_MM along the roots' closed direction (LASH_SEAM_DOWN further down) as the lid closes:
# closed, the lashes' roots crowd into a dark line along the seam. FI-1 measure (5th percentile of the linear luminance
# in the eye boxes at w = 1, default view): round 3 0.050 / 0.031 (a pale oval), the pre-merge cards' solid root band
# 0.0076 / 0.0047 (an open eye like eyeliner); clump cards alone 0.028 / 0.015
LASH_SEAM_MM = 2.4
# the ribbon's direction before LASH_SEAM_DOWN (deg above forward, over t): the lashes' round-4 first roots, not
# LASH_UP_ROOT's steeper ones (along those the closed ribbon pointed into the lower lid)
LASH_SEAM_ROOT = ((0.0, -40.0), (0.15, -44.0), (0.4, -38.0), (0.6, -30.0), (0.8, -26.0), (1.0, -28.0))
LASH_SEAM_DOWN = 18.0  # deg further down than the roots' closed direction (it lies along the lower lid, a line)
LASH_SEAM_REST = 0.01  # mm: its open extent (no degenerate triangles; invisible)
LASH_SEAM_STEP = 0.5   # mm between its segments along the margin
LASH_SEAM_FWD = 0.15   # mm in front of the margin's outline vertex
LASH_SEAM_FADE = 1.2   # mm over which it narrows to nothing at the trimmed ends
LASH_SEAM_STRANDS = 14  # its texture (one slot = one segment): crowded strand bases, LASH_SEAM_STRAND x the slot wide
LASH_SEAM_STRAND = (0.16, 0.30)


def _prof(prof, t):
    p = np.asarray(prof, float)
    return np.interp(t, p[:, 0], p[:, 1])


def _lash_slot_specs(seed=LASH_SEED):
    """Per atlas slot: (kind, root width mm, strands); a strand is a dict of normalised positions across the card
    (-0.5 .. 0.5): x0 at the root, drawn toward its clump's centre xm (to LASH_CLUMP_TIGHT of its offset) by s_meet,
    plus drift * s^2 and a tip fan; root width w0 (mm) and end (share of the card's length)."""
    rng = np.random.default_rng(seed)
    specs = []

    def loose(x0, wr, e0, e1):
        return dict(x0=x0, xm=x0 * 0.75, tight=0.0, s_meet=1.0, drift=rng.uniform(-0.08, 0.08), fan=0.0,
                    w0=rng.uniform(*wr), end=rng.uniform(e0, e1))
    for kind in LASH_SLOT_KINDS:
        W0 = LASH_CARD_MM[kind]
        st = []
        if kind == 'clump':
            # one or two clumps: 3-5 strands each whose roots spread LASH_CLUMP_SPREAD along the margin and gather into
            # a bundle (LASH_CLUMP_TIGHT of the spread) toward the tip, where they fan a little
            two = rng.uniform() < LASH_CLUMP_TWO
            centres = (rng.uniform(-0.28, -0.12), rng.uniform(0.12, 0.28)) if two else (rng.uniform(-0.12, 0.12),)
            for xc in centres:
                n = int(rng.integers(LASH_CLUMP_N[0], LASH_CLUMP_N[1] + 1)) - (1 if two else 0)
                spread = rng.uniform(*LASH_CLUMP_SPREAD) / W0 * (0.75 if two else 1.0)
                drift = rng.uniform(-0.06, 0.06)
                s_meet = rng.uniform(*LASH_CLUMP_MEET)
                end_c = rng.uniform(0.8, 0.98)
                for x0 in xc + np.linspace(-0.5, 0.5, n) * spread + rng.normal(0.0, 0.012, n):
                    st.append(dict(x0=x0, xm=xc, tight=1.0 - LASH_CLUMP_TIGHT, s_meet=s_meet, drift=drift,
                                   fan=rng.uniform(-0.05, 0.05), w0=rng.uniform(*LASH_STRAND_MM),
                                   end=end_c * rng.uniform(0.88, 1.0)))
            for _ in range(int(rng.integers(0, 2))):          # a loose strand beside them
                st.append(loose(rng.uniform(-0.42, 0.42), LASH_LOOSE_MM, 0.5, 0.9))
        elif kind == 'loose':
            for x0 in np.sort(rng.uniform(-0.38, 0.38, int(rng.integers(3, 5)))):
                st.append(loose(x0, LASH_LOOSE_MM, 0.55, 0.97))
        elif kind == 'seam':
            pass
        else:                       # lower: one long fine strand and one or two short ones (the fine root line)
            xs_ = np.sort(rng.uniform(-0.3, 0.3, int(rng.integers(1, 3))))
            long_k = int(rng.integers(len(xs_)))
            for k_, x0 in enumerate(xs_):
                st.append(loose(x0, LASH_LOWER_MM, *((0.8, 0.97) if k_ == long_k else (0.3, 0.6))))
        specs.append((kind, W0, st))
    return specs


def lash_texture(path_name='lash_basecolor.png', seed=LASH_SEED):
    """The lash atlas (RGBA, straight alpha): LASH_SLOTS slots across, each one card's strands, root at the bottom row
    (v = 0), tip at the top; the card's sampler clamps (build: extension EXTEND).

    Each strand is drawn with its exact box-filtered coverage across (full alpha inside, an anti-aliased edge,
    tapering to a point at its end); strands in a clump converge on the clump's centre line. Every texel carries the
    same near-black colour, so neither the mips nor lossy WebP pull a light colour into the strands' edges. At the
    photo framing a card covers ~2 px and its slot is minified ~30x: what shows there is the slot's mean coverage at
    each height (clumps ~0.45 at the root, thinning toward the tips), and the structure comes from the cards
    themselves (lengths, directions, gaps). The 'seam' slots hold crowded strand bases, periodic across the slot (the
    ribbon repeats it segment by segment)."""
    TW, TH = LASH_TEX
    sw = TW // LASH_SLOTS
    img = np.zeros((TH, TW, 4))
    img[..., :3] = C.linear_to_srgb(np.array(LASH_RGB))
    s = ((TH - 1 - np.arange(TH)) / (TH - 1))[:, None]      # 0 at the root (bottom row) .. 1 at the top
    xx = np.arange(sw)[None, :].astype(float)                 # texel left edges in the slot
    rng = np.random.default_rng(seed + 1)
    for k, (kind, W0, strands) in enumerate(_lash_slot_specs(seed)):
        a = np.zeros((TH, sw))
        if kind == 'seam':      # crowded strand bases: solid at the root, separate pointed tips (periodic across the
            for _ in range(LASH_SEAM_STRANDS):           # slot: the ribbon's segments repeat it along the margin)
                x0 = rng.uniform(0.0, sw)
                wd = rng.uniform(*LASH_SEAM_STRAND) * sw     # texels (the slot spans 1 mm of ribbon width here)
                end = rng.uniform(0.75, 1.0)
                w_ = wd * np.clip(1.0 - s / end, 0.0, 1.0) ** 0.7
                for sh in (-sw, 0.0, sw):
                    cov = np.clip(np.minimum(x0 + sh + 0.5 * w_, xx + 1.0) - np.maximum(x0 + sh - 0.5 * w_, xx), 0.0, 1.0)
                    a = np.maximum(a, cov)
            img[:, k * sw:(k + 1) * sw, 3] = a
            continue
        Ws = W0 * (1.0 - LASH_TAPER * s)                       # card width (mm) at s
        tpm = (sw - 2.0) / Ws                                   # texels per mm across (1-texel inset each side)
        for q in strands:
            xn = q['x0'] + (q['xm'] - q['x0']) * q['tight'] * C.smoothstep(0.0, q['s_meet'], s) + q['drift'] * s * s
            if q['s_meet'] < 1.0:
                xn = xn + q['fan'] * C.smoothstep(q['s_meet'], 1.0, s)
            u = 1.0 + (np.clip(xn, -0.45, 0.45) + 0.5) * (sw - 2.0)
            # full width over most of the length, tapering to a point over the last part (LASH_TAPER_POW)
            w = q['w0'] * np.clip(1.0 - np.clip(s / q['end'], 0.0, 1.0) ** LASH_TAPER_POW, 0.0, 1.0) ** 0.5 * tpm \
                * (1.0 + LASH_ROOT_FAT[0] * (1.0 - C.smoothstep(0.0, LASH_ROOT_FAT[1], s)))
            cov = np.clip(np.minimum(u + 0.5 * w, xx + 1.0) - np.maximum(u - 0.5 * w, xx), 0.0, 1.0)
            a = np.maximum(a, cov)
        img[:, k * sw:(k + 1) * sw, 3] = a
    C.save_image(path_name, img)
    return path_name


def _lash_margin(hb, side, upper):
    """One margin's outline vertices (head vertex indices), lateral canthus first, their points, arc length, the eye
    centre and the unit direction of the margin strip at each (outline vertex -> its inner vertex on the eyeball)."""
    name = 'fissure_L' if side > 0 else 'fissure_R'
    ec = hb.H.eye_center(side)
    loop = hb.chains[name]
    rel = hb.V[loop] - ec
    up_seq, lo_seq = HeadBuilder._split_margins(rel)
    seq = list(up_seq if upper else lo_seq)
    if rel[seq[0], 0] * side < rel[seq[-1], 0] * side:
        seq = seq[::-1]
    idx = [loop[k] for k in seq]
    P = hb.V[idx]
    cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    strip = hb.V[[hb.margin[name][k] for k in seq]] - P
    strip /= np.maximum(np.linalg.norm(strip, axis=1, keepdims=True), 1e-9)
    return idx, P, cum, ec, strip


def _seam_ribbon(hb, side, idx, P, cum, ec, s0, s1, out, slot, V, F, UV, blink):
    """The closed lash line along one upper margin (between the trimmed ends s0 .. s1, arc mm): a strip of quads, one
    per LASH_SEAM_STEP, whose far edge sits LASH_SEAM_REST from the roots while the eye is open and LASH_SEAM_MM along
    the roots' closed direction (LASH_UP_ROOT, LASH_UP_SPLAY turned with the lashes) when it is closed (blink extension
    'ext'); each quad maps the whole 'seam' slot."""
    TW, TH = LASH_TEX
    sw = TW // LASH_SLOTS
    u0, u1 = (slot * sw + 1.0) / TW, ((slot + 1) * sw - 1.0) / TW
    v0, v1 = 1.0 / TH, (TH - 1.0) / TH
    fwd, up = np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0])
    Lm = cum[-1]
    ss = np.arange(s0, s1, LASH_SEAM_STEP)
    ss = np.append(ss, s1)
    pts = []
    for s in ss:
        t = s / Lm
        j = min(max(int(np.searchsorted(cum, s, 'right')) - 1, 0), len(cum) - 2)
        f = (s - cum[j]) / max(cum[j + 1] - cum[j], 1e-9)
        i0, i1 = idx[j], idx[j + 1]
        pm = P[j] + f * (P[j + 1] - P[j])
        root = pm + fwd * LASH_SEAM_FWD
        a0, spl = np.radians(_prof(LASH_SEAM_ROOT, t)), np.radians(_prof(LASH_UP_SPLAY, t))
        horiz = np.cos(spl) * fwd + np.sin(spl) * out
        d0 = np.cos(a0) * horiz + np.sin(a0) * up
        a1 = a0 - np.radians(LASH_SEAM_DOWN)
        d1 = np.cos(a1) * horiz + np.sin(a1) * up
        fade = float(C.smoothstep(0.0, LASH_SEAM_FADE, s - s0) * C.smoothstep(0.0, LASH_SEAM_FADE, s1 - s))
        p0 = pm - ec
        off_r = hb.blink[side][i0] + f * (hb.blink[side][i1] - hb.blink[side][i0])
        mid_r = hb.blink_mid[side][i0] + f * (hb.blink_mid[side][i1] - hb.blink_mid[side][i0])
        p1 = p0 + off_r
        dphi = np.arctan2(p1[1], p1[2]) - np.arctan2(p0[1], p0[2])
        c_k = LASH_TURN * float(np.clip(np.hypot(p0[1], p0[2]) / LASH_TURN_R, 0.15, 1.0))
        rest = d0 * LASH_SEAM_REST
        pts.append((root, rest, d1 * (LASH_SEAM_MM * fade) - rest, off_r, mid_r, dphi * c_k))
    zero3 = np.zeros(3)
    for k in range(len(pts) - 1):
        base = len(V)
        for (root, rest, ext, off_r, mid_r, ang), u in ((pts[k], u0), (pts[k + 1], u1)):
            V.append(root)
            UV.append((u, v0))
            blink.append((len(V) - 1, root, ang, off_r, mid_r, zero3))
            V.append(root + rest)
            UV.append((u, v1))
            blink.append((len(V) - 1, root, ang, off_r, mid_r, ext))
        F.append((base, base + 2, base + 3, base + 1))


def build_lashes(hb):
    """Lash cards for both eyes (canonical mm) + per-side blink offsets and arc correctives: V, quads, UV, offs.

    Upper lashes: three staggered rows of cards along the upper margin's outline vertices (canthi trimmed, LASH_UP_ROWSPEC,
    pitch LASH_UP_PITCH x LASH_UP_PITCH_EYE); each card leaves its root forward and down (LASH_UP_ROOT) and curls up
    toward the tip (LASH_UP_TIP, LASH_CURL), longest and drooping most over the outer two thirds, turning toward the
    temple at the outer corner (LASH_UP_SPLAY), shorter at the inner end; LASH_UPRIGHT of the back row stand up. Lower
    lashes: one sparse row of short cards on the front edge of the outer 78 % of the lower margin, leaving it forward
    and curving down. Then the closed lash line (_seam_ribbon). One frame per eye for the directions (the head's
    forward, up and outward axes): a
    frame from the margin's own tangent swings round the corners. Each card is a strip along its lash (width along the
    margin's tangent, kept square to the lash) plus a crossed strip (LASH_CROSS) for the side views.

    Blink: a card rides its root on the margin (the margin's closed offset and arc corrective, interpolated between
    outline vertices) and turns rigidly about the canonical x axis through its root by the lid's angle there times
    LASH_TURN (upper; scaled down toward the canthi, where the margin lies near the eye's axis and the angle is large
    while the skin hardly moves; LASH_UPRIGHT[3] for the upright ones) or LASH_LOW_TURN (lower). A blink record may
    carry an extension 'ext' added to the vertex's offset from its root in the closed pose (half of it mid-blink): the
    seam ribbon opens that way."""
    V, F, UV = [], [], []
    blink = {1: [], -1: []}
    rng = np.random.default_rng(LASH_SEED)
    TW, TH = LASH_TEX
    sw = TW // LASH_SLOTS
    slots = {kd: [k for k, kk in enumerate(LASH_SLOT_KINDS) if kk == kd] for kd in ('clump', 'loose', 'lower', 'seam')}
    zero3 = np.zeros(3)
    fwd, up = np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0])
    s_fine = np.linspace(0.0, 1.0, 81)
    Fr = getattr(hb, 'F', None) or Frames(C.spec())
    stats = []
    for side in (1, -1):
        out = np.array([float(side), 0.0, 0.0])
        for upper in (True, False):
            # each margin draws from its own stream: tuning one leaves the others' lashes where they were
            rng = np.random.default_rng([LASH_SEED, side + 2, int(upper)])
            idx, P, cum, ec, strip = _lash_margin(hb, side, upper)
            Lm = cum[-1]
            if upper:
                s0, s1, pitch, rowspec = LASH_UP_TRIM[0], Lm - LASH_UP_TRIM[1], LASH_UP_PITCH, LASH_UP_ROWSPEC
            else:
                s0, s1, pitch, rowspec = LASH_LOW_SPAN[0], LASH_LOW_SPAN[1] * Lm, LASH_LOW_PITCH, ((LASH_LOW_FWD, 1.0, 'lower', 1.0, 0.0),)
            roots = []
            eye_pf = (lambda t_: float(_prof(LASH_UP_PITCH_EYE[side], t_))) if upper else (lambda t_: 1.0)
            for row, (_fw, _ls, _kd, pf, _da) in enumerate(rowspec):
                s = s0 + rng.uniform(0.0, 1.0) * _prof(pitch, s0 / Lm) * pf
                while s < s1:
                    roots.append((s, row))
                    s += _prof(pitch, s / Lm) * pf * eye_pf(s / Lm) * rng.uniform(*LASH_PITCH_JITTER['upper' if upper else 'lower'])
            n_regular = len(roots)
            if upper:                       # extra front-row cards over parts of the lid (own stream, appended)
                rng_x = np.random.default_rng([LASH_SEED, side + 2, 1, 9])
                for t0_, t1_, px_ in LASH_UP_EXTRA[side]:
                    s = max(t0_ * Lm, s0) + rng_x.uniform(0.0, px_)
                    while s < min(t1_ * Lm, s1):
                        roots.append((s, 0))
                        s += px_ * rng_x.uniform(0.7, 1.3)
            rng_k = np.random.default_rng([LASH_SEED, side + 2, int(upper), 10])     # the keep mask's stream
            n_cards = 0
            n_catch = 0
            n_drop = 0
            catch = np.asarray(C.landmarks()['eye_L' if side > 0 else 'eye_R']['catchlight'], float) if upper else None
            for k_card, (s, row) in enumerate(roots):
                t = s / Lm
                fw, len_share, kind, _pf, d_root = rowspec[row]
                j = min(max(int(np.searchsorted(cum, s, 'right')) - 1, 0), len(cum) - 2)
                f = (s - cum[j]) / max(cum[j + 1] - cum[j], 1e-9)
                i0, i1 = idx[j], idx[j + 1]
                Tg = P[min(j + 2, len(P) - 1)] - P[max(j - 1, 0)]
                Tg /= np.linalg.norm(Tg)
                root = P[j] + f * (P[j + 1] - P[j]) + fwd * fw
                if not upper:              # onto the margin itself (its front edge), not on the skin below it
                    sd = strip[j] + f * (strip[j + 1] - strip[j])
                    root = root + LASH_LOW_IN * sd / max(np.linalg.norm(sd), 1e-9)
                if upper:
                    if kind is None:
                        kind = 'loose' if rng.uniform() < _prof(LASH_LOOSE, t) else 'clump'
                    L = _prof(LASH_UP_LEN, t) * len_share * _prof(LASH_UP_LEN_EYE[side], t)
                    a0, a1, spl = _prof(LASH_UP_ROOT, t) + d_root, _prof(LASH_UP_TIP, t), _prof(LASH_UP_SPLAY, t)
                    upright = row == len(rowspec) - 1 and rng.uniform() < LASH_UPRIGHT[0]
                    if upright:              # a clump standing up, full length: its tips cross above the margin
                        a0, a1, kind, L = LASH_UPRIGHT[1], LASH_UPRIGHT[2], 'clump', _prof(LASH_UP_LEN, t) * 0.85
                    rows = LASH_ROWS
                else:
                    upright = False
                    L = _prof(LASH_LOW_LEN, t)
                    a0, a1, spl = LASH_LOW_ROOT, LASH_LOW_TIP, _prof(LASH_LOW_SPLAY, t)
                    rows = LASH_LOW_ROWS
                jit = LASH_JITTER['upper' if upper else 'lower']
                L *= float(np.clip(1.0 + jit[3] * rng.normal(), *LASH_LEN_CLIP))
                a0 = np.radians(a0 + jit[0] * rng.normal())
                a1 = np.radians(a1 + jit[1] * rng.normal())
                spl = np.radians(spl + jit[2] * rng.normal())
                slot = slots[kind][int(rng.integers(len(slots[kind])))]
                # a regular upper card is kept with the probability LASH_UP_KEEP (after its draws: the others keep theirs)
                if upper and k_card < n_regular and rng_k.uniform() >= _prof(LASH_UP_KEEP[side], t):
                    n_drop += 1
                    continue
                W0 = LASH_CARD_MM[kind]
                th = a0 + (a1 - a0) * s_fine ** LASH_CURL
                horiz = np.cos(spl) * fwd + np.sin(spl) * out
                dirs = np.cos(th)[:, None] * horiz + np.sin(th)[:, None] * up
                path = np.concatenate([[np.zeros(3)], np.cumsum((dirs[1:] + dirs[:-1]) * 0.5 / 80.0, axis=0)]) * L
                if upper and catch is not None:     # the photo shows both catchlights clear of the lashes
                    pxp = C.project(Fr.canon_to_char(root + path))[0]
                    near = np.where(np.linalg.norm(pxp - catch, axis=1) < LASH_CATCH_PX)[0]
                    if len(near):
                        path = path * max(near[0] / 80.0, 0.3)
                        n_catch += 1
                u0, u1 = (slot * sw + 1.0) / TW, ((slot + 1) * sw - 1.0) / TW
                # the root's blink: the margin's closed offset and arc corrective, and its turn
                p0 = P[j] + f * (P[j + 1] - P[j]) - ec
                off_r = hb.blink[side][i0] + f * (hb.blink[side][i1] - hb.blink[side][i0])
                mid_r = hb.blink_mid[side][i0] + f * (hb.blink_mid[side][i1] - hb.blink_mid[side][i0])
                p1 = p0 + off_r
                dphi = np.arctan2(p1[1], p1[2]) - np.arctan2(p0[1], p0[2])
                turn_k = LASH_UPRIGHT[3] if upright else (LASH_TURN if upper else LASH_LOW_TURN)
                c_k = turn_k * float(np.clip(np.hypot(p0[1], p0[2]) / LASH_TURN_R, 0.15, 1.0))
                for share in (1.0, LASH_CROSS):
                    base = len(V)
                    for sr in rows:
                        i = int(round(sr * 80))
                        d = dirs[i] / np.linalg.norm(dirs[i])
                        wa = Tg - (Tg @ d) * d
                        wa /= np.linalg.norm(wa)
                        wv = wa if share == 1.0 else np.cross(d, wa)
                        hw = 0.5 * W0 * (1.0 - LASH_TAPER * sr) * share
                        c = root + path[i]
                        v_ = (1.0 + sr * (TH - 2.0)) / TH
                        for e, u in ((-1.0, u0), (1.0, u1)):
                            V.append(c + e * hw * wv)
                            UV.append((u, v_))
                            blink[side].append((len(V) - 1, root, dphi * c_k, off_r, mid_r, zero3))
                    for r_i in range(len(rows) - 1):
                        a = base + 2 * r_i
                        F.append((a, a + 1, a + 3, a + 2))
                n_cards += 1
            if upper:
                _seam_ribbon(hb, side, idx, P, cum, ec, s0, s1, out, slots['seam'][0], V, F, UV, blink[side])
            stats.append(f'{"L" if side > 0 else "R"} {"upper" if upper else "lower"} {n_cards}'
                         + (f' ({len(roots) - n_regular} extra, {n_drop} masked, {n_catch} shortened at the catchlight)'
                            if upper else ''))
    V = np.array(V)
    print(f'[head] lashes: cards per margin {", ".join(stats)}; {len(F)} quads', flush=True)

    def turn(v, ang):
        """Rotate offsets v (3,) about the canonical x axis by ang (the blink's sense: + toward the camera-up)."""
        c_, s_ = math.cos(ang), math.sin(ang)
        return np.array([v[0], v[1] * c_ + v[2] * s_, -v[1] * s_ + v[2] * c_])
    offs = {}
    for side in (1, -1):
        off = np.zeros_like(V)
        mid = np.zeros_like(V)
        for vi, root, ang, off_r, mid_r, ext in blink[side]:
            d = V[vi] - root
            closed = root + off_r + turn(d + ext, ang)
            half = root + 0.5 * off_r + mid_r + turn(d + 0.5 * ext, 0.5 * ang)
            off[vi] = closed - V[vi]
            mid[vi] = half - 0.5 * (V[vi] + closed)
        offs[side] = off
        offs[(side, 'mid')] = mid
    return V, F, np.array(UV), offs

# ============================================================================ ear model
EAR_ATLAS_V = (0.004, 0.112)    # the ears' band at the bottom of the head texture (uv_head's cylinder starts at 0.12)
EAR_ATLAS_GAP = 0.012           # u between the islands (filtering margin)


def ear_mesh():
    """Generic adult ear (~60 x 33 mm) as a closed, smooth shell: head_shape.ear_shell (local frame u = from the face
    toward the back of the ear, v = up (0 at the lobe bottom), w = outward, the side you see; a cartilage plate with
    helix, scapha, antihelix, concha, tragus, antitragus and lobe, a thickness, a rolled rim, the root bent into the
    head). Returns its dict (V, F, cls, isl, uv_isl, sil)."""
    return HS.ear_shell()


def ear_atlas_loops(sh, side):
    """Per-loop UVs (face-corner order) of an ear shell (ear_mesh) in the head texture: four islands side by side in
    the bottom band EAR_ATLAS_V - Kyle's right ear's lateral and cranial islands, then his left ear's - each turned so
    the ear's height runs along u, all at one scale (even texel density, ~5 texels per mm; no texel serves both sides:
    the old map shared them between the front and the back and squeezed the walls into streaks)."""
    uvi = sh['uv_isl']
    ext = []
    for k in (0, 1):
        used = np.unique(np.concatenate([np.asarray(f) for f, i in zip(sh['F'], sh['isl']) if i == k]))
        ext.append((uvi[k, used].min(0), uvi[k, used].max(0)))
    lens = [hi[1] - lo[1] for lo, hi in ext]            # along the ear's height -> texture u
    wids = [hi[0] - lo[0] for lo, hi in ext]            # across it -> texture v
    k = min((EAR_ATLAS_V[1] - EAR_ATLAS_V[0]) / max(wids), (1.0 - 5 * EAR_ATLAS_GAP) / (2 * sum(lens)))
    u0, x = {}, EAR_ATLAS_GAP
    for key in ((-1, 0), (-1, 1), (1, 0), (1, 1)):
        u0[key] = x
        x += lens[key[1]] * k + EAR_ATLAS_GAP
    out = []
    for f, i in zip(sh['F'], sh['isl']):
        lo = ext[i][0]
        for vi in f:
            p = uvi[i, vi]
            out.append((u0[(side, i)] + (p[1] - lo[1]) * k, EAR_ATLAS_V[0] + (p[0] - lo[0]) * k))
    return np.array(out)


# ============================================================================ Blender
def build(collection=None):
    import bpy
    hb = HeadBuilder().run()
    F = hb.F
    head_V = F.canon_to_char(hb.V)
    faces = [tuple(int(i) for i in f) for f in hb.faces]
    uv_loops = hb.uv_head(hb.V, faces)
    # ears appended as extra islands
    allV = [head_V]
    allF = list(faces)
    ear_uv_loops = []
    base = len(head_V)
    ear_ranges = []
    for P, Fe, UVl, side in hb.ears:
        Xe = F.canon_to_char(P)
        allV.append(Xe)
        # (the free pinna only: build_ears lists its vertices first, the parts drawn into the head after them)
        ear_ranges.append((base, base + hb.ear_free.get(side, len(Xe)), side))
        allF.extend(tuple(int(i) + base for i in f) for f in Fe)
        ear_uv_loops.append(UVl)              # the ear's islands in the bottom band (ear_atlas_loops)
        base += len(Xe)
    X = np.vstack(allV)
    uvs = np.vstack([uv_loops] + ear_uv_loops)
    # photo projection UVs (preview + bake helper)
    puv, _ = C.project(X)
    photo_uv = np.stack([puv[:, 0] / C.IMG_W, 1.0 - puv[:, 1] / C.IMG_H], -1)
    photo_loops = np.array([photo_uv[i] for f in allF for i in f])

    me = C.mesh_from_arrays(C.OBJ_HEAD, X, allF, uvs={'UVMap': uvs, 'PhotoUV': photo_loops})
    ob = C.object_from_mesh(C.OBJ_HEAD, me, collection)
    mat = bpy.data.materials.get(C.MAT_SKIN) or C.pbr_material(C.MAT_SKIN, base_color=(0.55, 0.32, 0.25), roughness=0.55,
                                                               specular_level=0.45, subsurface=0.15)
    me.materials.append(mat)
    # vertex groups
    w = hb.groups(X)
    for bone, wt in w.items():
        vg = ob.vertex_groups.new(name=bone)
        for val in np.unique(np.round(wt, 3)):
            if val <= 0.0005:
                continue
            idx = np.where(np.abs(np.round(wt, 3) - val) < 1e-9)[0].tolist()
            vg.add(idx, float(val), 'REPLACE')
    # blink shape keys (head verts only; ears unchanged)
    ob.shape_key_add(name='Basis', from_mix=False)
    for side, name in ((1, C.MORPH_BLINK_L), (-1, C.MORPH_BLINK_R)):
        sk = ob.shape_key_add(name=name, from_mix=False)
        off = hb.blink[side]
        Vc = hb.V + off
        Xc = F.canon_to_char(Vc)
        co = X.copy()
        co[:len(Xc)] = Xc
        sk.data.foreach_set('co', co.astype(np.float32).ravel())
        sk.slider_min, sk.slider_max = 0.0, 1.0
        sk.value = 0.0            # Blender 5.x creates new keys at 1.0
    for side, name in ((1, C.MORPH_BLINK_L), (-1, C.MORPH_BLINK_R)):
        # arc corrective: the viewer adds it with weight 4w(1-w) so the lid follows the eyeball, not the chord
        sk = ob.shape_key_add(name=name + '_mid', from_mix=False)
        Xm = F.canon_to_char(hb.V + hb.blink_mid[side])
        co = X.copy()
        co[:len(Xm)] = Xm
        sk.data.foreach_set('co', co.astype(np.float32).ravel())
        sk.slider_min, sk.slider_max = 0.0, 1.0
        sk.value = 0.0
    # eyelashes: separate alpha-tested object with the same blink shape keys
    lV, lF, lUV, loffs = build_lashes(hb)
    lash_texture()
    lX = F.canon_to_char(lV)
    luv_loops = np.array([lUV[i] for f in lF for i in f])
    lme = C.mesh_from_arrays(C.OBJ_LASHES, lX, [tuple(int(i) for i in f) for f in lF], uvs={'UVMap': luv_loops})
    lob = C.object_from_mesh(C.OBJ_LASHES, lme, collection)
    # no specular: seen edge-on (the cards point at the camera) a glossy card mirrors the bright sky and the
    # lash line turns grey; the photo's lash line is the darkest thing in the face (L12-19)
    lmat = bpy.data.materials.get(C.MAT_LASH) or C.pbr_material(C.MAT_LASH, base_color_tex='lash_basecolor.png', alpha_clip=True,
                                                                double_sided=True, roughness=0.8, specular_level=0.0)
    # the atlas's slots must not wrap (a card's root rows onto its tip): clamp (glTF CLAMP_TO_EDGE)
    for nd in lmat.node_tree.nodes:
        if nd.type == 'TEX_IMAGE':
            nd.extension = 'EXTEND'
    lme.materials.append(lmat)
    # not an occluder in the Cycles bakes (head AO): a card is opaque to AO rays wherever its strands are not, and
    # round 4's ~1500 clump cards per side darkened the lid skin's occlusion around them (the pretarsal band, which
    # the closed lid stretches over the eye, most); three.js draws them without shadows anyway
    lob.visible_shadow = False
    lvg = lob.vertex_groups.new(name=C.BONE_HEAD)
    lvg.add(list(range(len(lX))), 1.0, 'REPLACE')
    lob.shape_key_add(name='Basis', from_mix=False)
    for side, name in ((1, C.MORPH_BLINK_L), (-1, C.MORPH_BLINK_R)):
        sk = lob.shape_key_add(name=name, from_mix=False)
        sk.data.foreach_set('co', F.canon_to_char(lV + loffs[side]).astype(np.float32).ravel())
        sk.slider_min, sk.slider_max = 0.0, 1.0
        sk.value = 0.0
    for side, name in ((1, C.MORPH_BLINK_L), (-1, C.MORPH_BLINK_R)):
        sk = lob.shape_key_add(name=name + '_mid', from_mix=False)
        sk.data.foreach_set('co', F.canon_to_char(lV + loffs[(side, 'mid')]).astype(np.float32).ravel())
        sk.slider_min, sk.slider_max = 0.0, 1.0
        sk.value = 0.0
    ob['km_fit_errors_px'] = {k: round(v, 2) for k, v in hb.fit_errors.items()}
    ob['km_ear_vertex_ranges'] = [list(r) for r in ear_ranges]
    ob['km_head_vertex_count'] = int(len(head_V))
    print(f'[head] KM_Head: {len(X)} verts, {len(allF)} faces')
    return {C.OBJ_HEAD: ob, C.OBJ_LASHES: lob, '_builder': hb}


def photo_material(name='KM photo projection'):
    import bpy
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    bsdf = nt.nodes.new('ShaderNodeBsdfPrincipled')
    uvn = nt.nodes.new('ShaderNodeUVMap'); uvn.uv_map = 'PhotoUV'
    tex = nt.nodes.new('ShaderNodeTexImage')
    tex.image = C.load_image(str(C.PHOTO), 'sRGB')
    tex.extension = 'EXTEND'
    nt.links.new(uvn.outputs['UV'], tex.inputs['Vector'])
    nt.links.new(tex.outputs['Color'], bsdf.inputs['Base Color'])
    bsdf.inputs['Roughness'].default_value = 0.6
    nt.links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])
    return mat


if __name__ == '__main__':
    import bpy
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    out = Path(argv[0]) if argv else C.PREVIEW_DIR / 'head'
    out.mkdir(parents=True, exist_ok=True)
    C.reset_scene()
    objs = build()
    ob = objs[C.OBJ_HEAD]
    s = C.spec()
    for side in ('L', 'R'):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=C.EYEBALL_RADIUS, location=tuple(s[f'eye_center_{side}']), segments=48, ring_count=24)
        e = bpy.context.active_object
        e.data.materials.append(C.pbr_material('eye stand-in', base_color=(0.75, 0.72, 0.70), roughness=0.15))
        bpy.ops.object.shade_smooth()
    scene = bpy.context.scene
    # clay views
    scene.render.engine = 'BLENDER_WORKBENCH'
    scene.display.shading.light = 'STUDIO'
    scene.display.shading.color_type = 'MATERIAL'
    scene.render.film_transparent = True
    cam = C.photo_camera()
    C.render_to(out / 'clay_front.png', camera=cam)
    em = s['eye_mid']
    tgt = em + np.array([0, 0.05, -0.03])
    views = {'q_R': (-35, 0), 'side_R': (-90, 0), 'q_L': (35, 0), 'below': (0, -28), 'eye_close': (0, 0)}
    for name, (yaw, pitch) in views.items():
        yr, pr = math.radians(yaw), math.radians(pitch)
        dist = 0.75 if name != 'eye_close' else 0.22
        t = tgt if name != 'eye_close' else s['eye_center_R'] + np.array([0.0, 0.0, 0.0])
        loc = t + dist * np.array([math.sin(yr) * math.cos(pr), -math.cos(yr) * math.cos(pr), math.sin(pr)])
        c2 = C.look_camera('cam_' + name, loc, t, lens=85)
        C.render_to(out / f'clay_{name}.png', camera=c2, resolution=(700, 800))
    # blink check
    kb = ob.data.shape_keys.key_blocks
    kb[C.MORPH_BLINK_R].value = 1.0
    kb[C.MORPH_BLINK_L].value = 1.0
    C.render_to(out / 'clay_blink_eye.png', camera=bpy.data.objects['cam_eye_close'], resolution=(700, 800))
    C.render_to(out / 'clay_blink_front.png', camera=cam, resolution=(C.IMG_W, C.IMG_H))
    kb[C.MORPH_BLINK_R].value = 0.5
    kb[C.MORPH_BLINK_L].value = 0.5
    C.render_to(out / 'clay_blink_half.png', camera=bpy.data.objects['cam_eye_close'], resolution=(700, 800))
    kb[C.MORPH_BLINK_R].value = 0.0
    kb[C.MORPH_BLINK_L].value = 0.0
    # photo-projected views (Cycles, sky light)
    ob.data.materials[0] = photo_material()
    C.setup_preview_world()
    C.cycles_settings(samples=32, transparent=True)
    C.render_to(out / 'photo_front.png', camera=cam, resolution=(C.IMG_W, C.IMG_H))
    for name in ('q_R', 'q_L', 'side_R'):
        C.render_to(out / f'photo_{name}.png', camera=bpy.data.objects['cam_' + name], resolution=(700, 800))
    bpy.ops.wm.save_as_mainfile(filepath=str(out / 'head_preview.blend'))
    print('[head] previews ->', out)
