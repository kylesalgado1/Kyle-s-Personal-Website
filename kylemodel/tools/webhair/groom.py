"""Strand hair for the turntable: real hair curves instead of the photo-registered shell.

The website's hair (KM_Hair cards + KM_HairCap + the photo-projected KM_HairShell) is built for one camera; from the
sides and the back the shell is a lumpy surface with a jagged hem. Here the same photo-fitted hair model
(kylemodel/src/hair.py: the envelope lofted from the photo's hair outline, the flow field with the fringe sweep and
the part, the layer lengths, and the rules that stop strands where the photo shows skin or the ears) grows ~1,500
guide strands, and every scalp root gets a real strand interpolated from the nearest guides:

* a guide is carried to a child root by the rotation about the hair centre that maps one root direction onto the
  other, so the child keeps the guide's layer (its distance from the head) and shape; the rotation angle shrinks
  along the strand (clumping: tips converge on the guide), and part of the children blend two or three guides so
  the clumps do not read as ropes;
* each child is cut where hair.region_ok ends it (the photo's fringe edge with its pointed clumps, the clear lower
  ears, the sideburn diagonal, the layered lengths at the back), then posed with the head (head.R_POSE), kept
  outside KM_Head and stopped at the hood;
* the photo's hand-traced fringe clumps (hair.GUIDES) become bundles of strands along the traced lines.

Output: one Curves object ``KM_HairStrands`` with a Principled Hair BSDF, and a ``km_scalp`` vertex attribute on
KM_Head that the Skin material uses to keep the scalp dark under the roots.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tt  # noqa: E402

sys.path.insert(0, str(tt.KM / 'src'))
import common as C  # noqa: E402
import hair as H  # noqa: E402

NAME = 'KM_HairStrands'
SEED = 4127
NP = 20                       # points per strand
N_ROOTS = 85000               # strands (a scalp carries ~100,000 hairs)
K_NEAR = 3                    # guides blended per child
BLEND_SHARE = 0.72            # share of children that blend guides (the others ride one guide: the clump's body)
BLEND_MAX_TIP = 0.022         # m: guides whose carried tips end further apart than this are not blended (the part)
# ... compared at the same normalised length, that also kept apart guides of different lengths running the same way
# (the layers at the back): the children there rode one guide each, in vertical streaks like parts. Such guides are now
# compared, and blended, at the same distance from the root (a shorter guide continues alongside the nearest one, a
# longer one is cut at its length): only guides that run different ways stay apart, and each child keeps the length
# of its nearest guide (blending at the normalised length shortened the nape: 322 px of the photo's hair lost)
BLEND_ALIGN_AZ = 60.0         # deg |azimuth| of the root: from here back (the fringe's pointed clumps stay as they were)
CLUMP_TIP = (0.12, 0.60)      # share of the root offset removed at the tip (per strand, uniform in this range)
CLUMP_POW = 1.6
LEN_VAR = 0.40                # tips end up to this share earlier (random ** 1.3: the ends thin out gradually)
LEN_VAR_CRISP = 0.03          # ... on strands the photo's own edges end (the fringe's edge stays where it is)
LEN_VAR_CUT = 0.10            # ... on the other strands a rule ends (a layer's length, the ears, the sideburns)
LEN_VAR_FRONT = 0.06          # ... on free ends in front of the ears
LEN_VAR_BACK = 0.25           # ... on strands a rule ends behind the ears (HEM_Y)
# The ledge. Behind the ears the outer layers end at one height (hair.OUT_*), over the longer inner layers, in a blunt
# hem and a shelf standing ~3 cm off the nape. There (the photo camera does not see these ends) each clump ends at its
# own height and the last few cm of the outer layers tuck in toward the head, into the layers under them.
HEM_ZOFF = 0.020              # m: a clump ends up to this much higher (random ** 2: most near the full length)
HEM_ZOFF_STRAND = 0.006       # m: ... and each strand up to this much more
HEM_Y = (0.015, 0.045)        # m of depth behind the head's centre over which this sets in (none in front of the ears)
HEM_H = (0.70, 0.86)          # hair-layer height: the outer layers only (the inner layers' ends are the photo's nape)
TUCK = 0.85                   # share of a tip's distance off the head (beyond TUCK_TO) taken away
TUCK_LEN = 0.050              # m: from this far before the tip
TUCK_TO = 0.010               # m off the head: the least it tucks to
TUCK_Z = (1.640, 1.680)       # full below the first height, none above the second (ear level and below)
EYE_CLEAR = 0.009             # m above the eyes' centre: the lowest the fringe hangs over the outer half of an eye
EYE_ZONE = (0.024, 0.072)     # m from the midline: where that holds (the eye's outer half to the temple)
LAYER_JITTER = 0.0013         # m (sd): each strand's own height in the hair layer, so a clump is a bundle, not a sheet
FRIZZ = (0.0011, 0.0045, 0.04)   # m at the tip: ordinary strands, loose strands, share of loose strands
RADIUS = (0.000062, 0.000022)    # m at the root / tip (thick East Asian hair: ~0.1 mm diameter)
HEAD_CLEAR = (0.0002, 0.0013)    # m off the skin at the root / from 15 % of the length on
HOOD_CLEAR = 0.003
TRACED_PER_CARD = 55          # strands per hand-traced fringe card
SIDEBURN_DROP = 0.008         # m: the hair in front of the ears ends this much lower than hair.SIDEBURN_Z (the photo's
                              # hair mask reaches the ear tops; measured by src/hair_gate.py)
SCALP_RGB = (0.011, 0.008, 0.008)    # linear: the skin between the roots, in shadow
# Depth. hair.py places the hair for the photo's camera: what that camera sees beside the face (the curtains over the
# temples) hangs ~3 cm in front of the temples, and from the side it covered the eyes. Those points slide back along
# the photo camera's rays (the frontal picture does not change) until they lie this close to the head.
DRAPE_LOW = (0.005, 0.015)    # m off the head, inner / outer layer: beside the face (below DRAPE_ZMID[0])
DRAPE_HIGH = (0.008, 0.026)   # ... around the forehead and the temples (above DRAPE_ZMID[1])
DRAPE_ZMID = (1.660, 1.720)
DRAPE_Z = (1.735, 1.780)      # the limit fades out between these heights (the top keeps its volume)
DRAPE_Y = (0.000, 0.030)      # ... and behind this depth (the back keeps hair.py's layering)
DRAPE_AZ = (55.0, 100.0)      # ... and toward the side of the head (deg of azimuth), where the photo's rays run along it
                              # (above DRAPE_SEAM_Z only, see below)
DRAPE_SEAM_Z = (1.670, 1.700) # the seam handling below sets in between these heights
# Seams. Where the limit ended, the slid hair (1-2 cm off the head) met hair that kept hair.py's volume (3-4 cm) in
# a step: from the side a seam behind the temple with the front hair ending like a separate piece (60-120 and 240-300
# deg), from the front an arc where the top sits over the side hair. Above DRAPE_SEAM_Z three things made it a step:
# * beside the head the rays run along it and cannot bring a point within the limit, so each such point slid to its
#   ray's closest approach to the head - all of them to the widest part of the head (y ~ 0), where they piled up in
#   a sheet standing out from the head. Now the limit is taken where the point arrives and it fades out toward the
#   side of the head (DRAPE_AZ): those points stop on a sloping surface, sooner the further out they are;
# * a fade used to add a fixed 8 cm to the limit, which ended its effect within a few mm; now it releases each point
#   toward its own distance off the head (limit x w + own distance x (1 - w));
# * the slides were smoothed only along each strand: neighbouring strands slid 3 cm and 0 cm. Now the slide is also
#   averaged over the points around each point (DRAPE_BLUR), never bringing a point closer to the head than the inner
#   layer's limit (past that, beside the face, the cheek would hide it from the photo camera).
# Below DRAPE_SEAM_Z (the curtain beside the face, from the hem to about the fringe) the slide stays as it was: there
# the full slide is what makes the curtain recede on a diagonal from the temple to the ear, with loose ends on the
# temple, as in the profile photos; held forward it read as a flat-bottomed block.
DRAPE_BLUR = 0.010            # m: sd of that average
DRAPE_BLUR_VOXEL = 0.003      # m: grid it is computed on
# Below the ears the lowest layer flicked out sideways, past the photo's outline of Kyle (the largest area the
# render showed outside it): those points move sideways, toward the neck, until the photo camera sees them inside
# the outline (reference/masks/person.png)
NAPE_Z = (1.600, 1.665)       # full below the first height, none above the second
NAPE_INSIDE_PX = 3            # how far inside the outline they end up
NAPE_SEARCH_PX = 90
# Behind and below the ears (seen from 210-240 deg) the neck showed through the hair in bare streaks: few strands
# reach there, and their tips gathered into clumps with gaps between them. Roots on that patch of scalp are drawn
# more often and their tips gather less.
NAPE_DENSITY = 1.0            # extra root density there (1 = twice as many)
NAPE_UNCLUMP = 0.7            # share of the clumping (CLUMP_TIP) taken off there
NAPE_PATCH_AZ = (95.0, 108.0, 150.0, 135.0)   # deg |azimuth| of the root: fades in, full, ..., fades out
NAPE_PATCH_EL = (30.0, 10.0)  # deg elevation of the root: none above the first, full below the second
# At the whorl the flow has no direction, so its strands left the scalp straight up and stood ~15 mm proud in a
# braided-looking tuft (135-150 deg). Near it they lie lower: their height above the root, shared out along the
# strand, is cut by up to WHORL_FLAT.
WHORL_R = 12.0                # deg from the whorl: where this fades out
WHORL_FLAT = 0.8              # share of that height taken off at the whorl itself (fades to none at WHORL_R)
CROWN_EL_FRONT = (42.0, 55.0) # deg: above this elevation of the root every child blends its three nearest guides (around
                              # the whorl the guides diverge, and children riding one guide each read as ropes) ...
CROWN_EL = (36.0, 50.0)       # ... lower toward the back: from 42-55 deg there the ropes' lower ends showed as a flat
                              # ribbon on the crown at 90 deg (over the forehead it stays, for the fringe and the part)
CROWN_EL_AZ = (60.0, 100.0)   # deg |azimuth| of the root over which it goes from the first to the second
DRAPE_SMOOTH = 5              # passes of smoothing of the offsets along each strand (no kinks where a limit starts)
SDF_VOXEL = 0.003
SHEEN = 0.72                  # share of the hair BSDF kept (the rest absorbs): black hair under a large soft light


def log(msg):
    print(f'[groom] {msg}', flush=True)


def _resample(p, n):
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    s = np.linspace(0.0, cum[-1], n)
    return np.stack([np.interp(s, cum, p[:, j]) for j in range(3)], -1), float(cum[-1])


def _at(P, u):
    """P (N, n, 3) uniformly parameterised on [0, 1], sampled at u (N, m) in [0, 1]."""
    N, n, _ = P.shape
    x = np.clip(u, 0.0, 1.0) * (n - 1)
    i0 = np.clip(np.floor(x).astype(int), 0, n - 2)
    f = (x - i0)[..., None]
    rows = np.arange(N)[:, None]
    return P[rows, i0] * (1 - f) + P[rows, i0 + 1] * f


def _resample_many(P, t_end):
    """P (N, NP, 3) uniformly parameterised on [0, 1]; keep [0, t_end] and resample it to NP points."""
    N, n, _ = P.shape
    t = np.linspace(0.0, 1.0, n)[None, :] * t_end[:, None] * (n - 1)
    i0 = np.clip(np.floor(t).astype(int), 0, n - 2)
    f = (t - i0)[..., None]
    rows = np.arange(N)[:, None]
    return P[rows, i0] * (1 - f) + P[rows, i0 + 1] * f


_SIDEBURN_Z0 = H.SIDEBURN_Z


def _ss(e0, e1, x):
    t = np.clip((np.asarray(x, float) - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _norm(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def context():
    H.SIDEBURN_Z = _SIDEBURN_Z0 - SIDEBURN_DROP
    k = H.ctx()
    head = bpy.data.objects[C.OBJ_HEAD]
    hood = bpy.data.objects.get(C.OBJ_HOODIE)
    k.ear_geom = H._ear_geom_from_head(k, head) or H._ear_geom_proxy(k)
    k.hood = hood.name if hood is not None else None
    return k, head, hood


def guides(k, hood):
    t = time.time()
    strands = H.make_strands(k)
    if hood is not None:
        strands, n_cut, n_drop = H.clip_strands_to_surface(k, strands, H._bvh_world(hood), H.HOOD_CLEAR, zmax=1.62)
    reg = [s for s in strands if 'guide' not in s and not s.get('fly')]
    traced = [s for s in strands if 'guide' in s]
    G = np.zeros((len(reg), NP, 3))
    for i, s in enumerate(reg):
        G[i], _ = _resample(s['p'], NP)
    info = dict(h=np.array([s['h'] for s in reg]), tone=np.array([s['tone'] for s in reg]),
                layer=np.array([s['layer'] for s in reg]), crisp=np.array([s['crisp'] for s in reg]))
    log(f'{len(reg)} guides, {len(traced)} traced fringe cards ({time.time() - t:.1f} s)')
    return G, info, traced


def _nape_patch(az, el):
    """0..1: the scalp behind and below the ears (root azimuth / elevation in degrees)."""
    a = np.abs(az)
    return _ss(*NAPE_PATCH_AZ[:2], a) * _ss(*NAPE_PATCH_AZ[2:], a) * _ss(*NAPE_PATCH_EL, el)


def children(k, G, info, n_roots=N_ROOTS, seed=SEED):
    """Interpolated strands in the canonical hair frame: (N, NP, 3) plus per-strand h, tone."""
    rng = np.random.default_rng(seed)
    S, D, dist = H.scalp_candidates(k, n=int(n_roots * 2.05), seed=seed)
    if len(S) > n_roots:
        # behind and below the ears the strands that reach the nape come from a small patch of scalp: more roots there
        az_s, el_s = H.azel(k, S)
        dens = 1.0 + NAPE_DENSITY * _nape_patch(az_s, el_s)
        sel = rng.choice(len(S), n_roots, replace=False, p=dens / dens.sum())
        S, D, dist = S[sel], D[sel], dist[sel]
    N = len(S)
    gd = _norm(G[:, 0] - k.O)
    # nearest guides by root direction
    idx = np.zeros((N, K_NEAR), int)
    cosang = np.zeros((N, K_NEAR))
    for a in range(0, N, 8000):
        dots = D[a:a + 8000] @ gd.T
        part = np.argpartition(-dots, K_NEAR, axis=1)[:, :K_NEAR]
        d = np.take_along_axis(dots, part, 1)
        o = np.argsort(-d, axis=1)
        idx[a:a + 8000] = np.take_along_axis(part, o, 1)
        cosang[a:a + 8000] = np.take_along_axis(d, o, 1)
    ang = np.arccos(np.clip(cosang, -1.0, 1.0))
    t = np.linspace(0.0, 1.0, NP)
    c_tip = rng.uniform(*CLUMP_TIP, N)
    # ... and their tips do not gather into clumps (the gaps between clumps showed the neck through the hair)
    nape = _nape_patch(*H.azel(k, S))
    c_tip = c_tip * (1.0 - NAPE_UNCLUMP * nape)
    # crisp guides (ended by the photo's own edges) keep their children tight: the fringe's pointed clumps
    keep = 1.0 - c_tip[:, None] * t[None, :] ** CLUMP_POW          # share of the root offset kept along the strand
    carried = np.zeros((K_NEAR, N, NP, 3))
    for j in range(K_NEAR):
        g = G[idx[:, j]] - k.O                                       # (N, NP, 3)
        axis = _norm(np.cross(gd[idx[:, j]], D))
        phi = ang[:, j][:, None] * keep                              # (N, NP)
        c, s = np.cos(phi)[..., None], np.sin(phi)[..., None]
        ax = axis[:, None, :]
        carried[j] = g * c + np.cross(ax, g) * s + ax * np.sum(ax * g, -1, keepdims=True) * (1 - c)
    w = 1.0 / (ang ** 2 + (0.012 / 0.095) ** 2 * 0.05)
    tip_gap = np.linalg.norm(carried[:, :, -1] - carried[0][None, :, -1], axis=-1).T      # (N, K)
    # guides of different lengths (the layers at the back) compared at the same distance from the root: a shorter
    # guide continues past its end alongside the nearest guide, a longer one is cut at its length
    L = np.linalg.norm(np.diff(carried, axis=2), axis=-1).sum(-1)                       # (K, N)
    aligned = carried.copy()
    for j in range(1, K_NEAR):
        s_arc = t[None, :] * L[0][:, None]
        pj = _at(carried[j], np.clip(s_arc / np.maximum(L[j][:, None], 1e-6), 0.0, 1.0))
        ext = carried[j][:, -1:, :] + carried[0] - _at(carried[0], np.broadcast_to(
            np.clip(L[j] / np.maximum(L[0], 1e-6), 0.0, 1.0)[:, None], s_arc.shape))
        aligned[j] = np.where((s_arc > L[j][:, None])[..., None], ext, pj)
    gap_al = np.linalg.norm(aligned[:, :, -1] - carried[0][None, :, -1], axis=-1).T      # (N, K)
    near = tip_gap < BLEND_MAX_TIP
    use_al = ~near & (gap_al < BLEND_MAX_TIP) & (np.abs(H.azel(k, S)[0]) > BLEND_ALIGN_AZ)[:, None]
    az_r, el_r = H.azel(k, S)
    back = _ss(CROWN_EL_AZ[0], CROWN_EL_AZ[1], np.abs(az_r))
    lo = CROWN_EL_FRONT[0] + (CROWN_EL[0] - CROWN_EL_FRONT[0]) * back
    hi = CROWN_EL_FRONT[1] + (CROWN_EL[1] - CROWN_EL_FRONT[1]) * back
    crown = el_r > lo + (hi - lo) * rng.uniform(0.0, 1.0, N)
    w = w * (near | use_al | crown[:, None])
    solo = (rng.random(N) > BLEND_SHARE) & ~crown
    w[solo, 1:] = 0.0
    w = w / w.sum(1, keepdims=True)
    comp = np.where(use_al.T[..., None, None], aligned, carried)
    P = k.O + np.einsum('nk,knpc->npc', w, comp)
    log(f'children: {int(use_al.any(1).sum())} blend guides of another length')
    h = np.sum(w * info['h'][idx], 1)
    tone = np.sum(w * info['tone'][idx], 1) * (1.0 + rng.normal(0.0, 0.05, N))
    crisp = info['crisp'][idx[:, 0]]
    # at the whorl the strands leave the scalp straight up (the flow has no direction there) and stood ~15 mm proud
    # in a tuft: there they lie lower
    a_w = np.degrees(np.arccos(np.clip(D @ _norm(k.whorl - k.O), -1.0, 1.0)))
    flat_w = WHORL_FLAT * _ss(WHORL_R, 0.0, a_w)
    r = np.linalg.norm(P - k.O, axis=-1)
    P = k.O + (P - k.O) * ((r[:, :1] + (r - r[:, :1]) * (1.0 - flat_w[:, None])) / np.maximum(r, 1e-9))[..., None]
    # each strand's own height in the layer (none at the root), then frizz
    lift = rng.normal(0.0, LAYER_JITTER, N) + 0.0004
    P = P + _norm(P - k.O) * (lift[:, None] * np.clip(t / 0.22, 0.0, 1.0)[None, :])[..., None]
    loose = rng.random(N) < FRIZZ[2]
    amp = np.where(loose, FRIZZ[1], FRIZZ[0]) * rng.uniform(0.4, 1.0, N)
    v1, v2 = _norm(rng.normal(size=(N, 3))), _norm(rng.normal(size=(N, 3)))
    ph = rng.uniform(0, 2 * np.pi, (N, 2))
    fr = rng.uniform(0.6, 1.7, (N, 2))
    grow = t[None, :] ** 1.4
    off = (v1[:, None, :] * np.sin(2 * np.pi * fr[:, :1] * t[None, :] + ph[:, :1])[..., None]
           + v2[:, None, :] * np.sin(2 * np.pi * fr[:, 1:] * t[None, :] + ph[:, 1:])[..., None])
    P = P + off * (amp[:, None] * grow)[..., None]
    return P, h, tone, crisp, rng, idx[:, 0]


def traced_bundles(k, traced, rng):
    """The photo's hand-traced fringe clumps: a bundle of strands around each traced card line."""
    out, tones = [], []
    for s in traced:
        p, L = _resample(s['p'], NP)
        tan = _norm(np.gradient(p, axis=0))
        rad = _norm(p - k.O)
        side = _norm(np.cross(tan, rad))
        n = TRACED_PER_CARD
        u = rng.uniform(-0.5, 0.5, n) * s['width']
        lift = rng.uniform(-0.0006, 0.0010, n)
        taper = (1.0 - 0.75 * np.linspace(0, 1, NP) ** 1.5)[None, :, None]
        q = p[None] + side[None] * u[:, None, None] * taper + rad[None] * lift[:, None, None]
        out.append(q)
        tones.append(np.full(n, s['tone']) * (1.0 + rng.normal(0.0, 0.05, n)))
    if not out:
        return np.zeros((0, NP, 3)), np.zeros(0), np.zeros(0)
    P = np.concatenate(out)
    return P, np.full(len(P), 0.92), np.concatenate(tones)


def clip_by_photo_rules(k, P, h, rng, crisp=None, clump=None):
    """Cut every strand at the first point hair.region_ok rejects (fringe edge, ears, sideburns, layer lengths),
    then thin the ends: strands end a little earlier at random, so hems are soft and layered, not ruled lines."""
    N = len(P)
    jit = rng.random(N)
    ero = rng.choice(6, N, p=[0.30, 0.22, 0.18, 0.14, 0.10, 0.06])
    z_eye = float(C.spec()['eye_mid'][2])
    jit2 = rng.random(N)

    # behind the ears each clump ends at its own height (the photo camera does not see these ends)
    zo = np.zeros(N)
    if clump is not None and HEM_ZOFF > 0:
        r2 = np.random.default_rng(SEED + 11)
        zo = (HEM_ZOFF * r2.random(int(clump.max()) + 1)[clump] ** 2 + HEM_ZOFF_STRAND * r2.random(N)) * _ss(*HEM_H, h)

    def allowed(pts, hh, jj, ee, j2, zz):
        ok = H.region_ok(k, pts, hh, jj, ee, zoff=zz * _ss(HEM_Y[0], HEM_Y[1], pts[:, 1]))
        # over the outer half of each eye no hair hangs lower than the lid's crease: the photo's fringe reaches the
        # lash line at the outer corner of Kyle's left eye, and from the side that hides the eye (EYE_CLEAR)
        q = H.posed(k, pts)
        dx = np.abs(q[:, 0] - k.x0)
        ok &= ~((q[:, 1] < -0.040) & (dx > EYE_ZONE[0] + 0.006 * j2) & (dx < EYE_ZONE[1])
                & (q[:, 2] < z_eye + EYE_CLEAR - 0.004 * jj))
        return ok

    ok = np.ones((N, NP), bool)
    flat = P.reshape(-1, 3)
    hh, jj, ee, j2, zz = (np.repeat(v, NP) for v in (h, jit, ero, jit2, zo))
    for a in range(0, len(flat), 250000):
        sl = slice(a, a + 250000)
        ok.reshape(-1)[sl] = allowed(flat[sl], hh[sl], jj[sl], ee[sl], j2[sl], zz[sl])
    ok[:, 0] = True
    first_bad = np.where(ok.all(1), NP, np.argmin(ok, axis=1))
    keep = first_bad >= 2
    cut = first_bad < NP                       # ended by a rule (a photo edge or a layer's length)
    # where exactly between the last allowed point and the first refused one (a segment is ~5 mm: half of one is
    # 4 px of the photo's fringe edge)
    ci = np.nonzero(cut & (first_bad >= 1))[0]
    lo = np.zeros(len(ci))
    hi = np.ones(len(ci))
    A, Bp = P[ci, first_bad[ci] - 1], P[ci, first_bad[ci]]
    for _ in range(4):
        mid = 0.5 * (lo + hi)
        okm = allowed(A + (Bp - A) * mid[:, None], h[ci], jit[ci], ero[ci], jit2[ci], zo[ci])
        lo = np.where(okm, mid, lo)
        hi = np.where(okm, hi, mid)
    t_end = np.ones(N)
    t_end[ci] = (first_bad[ci] - 1 + lo) / (NP - 1)
    # children of the guides the photo's own edges end stop where their guide stops, cut here or not (most reach
    # the edge with their guide and are never cut: with the free ends' variation the fringe ended ~1 cm high)
    is_crisp = cut if crisp is None else crisp
    # free ends: full variation at the back (soft, layered hems), little on the front half, where the guides' ends ARE
    # the photo's hem (the fringe over the brows, the hair beside the neck)
    free = LEN_VAR_FRONT + (LEN_VAR - LEN_VAR_FRONT) * _ss(-0.030, 0.030, P[:, -1, 1])
    var_cut = LEN_VAR_CUT + (LEN_VAR_BACK - LEN_VAR_CUT) * _ss(HEM_Y[0], HEM_Y[1], P[:, -1, 1])
    var = np.where(is_crisp, LEN_VAR_CRISP, np.where(cut, var_cut, free))
    t_end = t_end * (1.0 - var * rng.random(N) ** np.where(var > LEN_VAR_CRISP, 1.3, 2.2))
    return _resample_many(P, t_end), keep


class HeadField:
    """Signed distance to an object's surface on a grid (m; negative inside), trilinear."""

    def __init__(self, obj, lo=(-0.150, -0.170, 1.440), hi=(0.170, 0.180, 1.810), voxel=SDF_VOXEL):
        t0 = time.time()
        bvh = H._bvh_world(obj)
        self.lo, self.v = np.array(lo, float), float(voxel)
        self.n = np.ceil((np.array(hi) - self.lo) / voxel).astype(int) + 1
        ax = [self.lo[i] + voxel * np.arange(self.n[i]) for i in range(3)]
        D = np.empty(self.n, np.float32)
        find = bvh.find_nearest
        for i, x in enumerate(ax[0]):
            for j, y in enumerate(ax[1]):
                row = D[i, j]
                for m, z in enumerate(ax[2]):
                    loc, nrm, _, d = find((x, y, z))
                    row[m] = -d if (x - loc[0]) * nrm[0] + (y - loc[1]) * nrm[1] + (z - loc[2]) * nrm[2] < 0.0 else d
        self.D = D
        log(f'head distance field {tuple(int(v) for v in self.n)} ({time.time() - t0:.1f} s)')

    def __call__(self, P):
        g = np.clip((np.asarray(P, float) - self.lo) / self.v, 0.0, self.n - 1.001)
        i = np.floor(g).astype(int)
        f = g - i
        D = self.D
        x0, y0, z0 = i[:, 0], i[:, 1], i[:, 2]
        fx, fy, fz = f[:, 0], f[:, 1], f[:, 2]
        c00 = D[x0, y0, z0] * (1 - fx) + D[x0 + 1, y0, z0] * fx
        c10 = D[x0, y0 + 1, z0] * (1 - fx) + D[x0 + 1, y0 + 1, z0] * fx
        c01 = D[x0, y0, z0 + 1] * (1 - fx) + D[x0 + 1, y0, z0 + 1] * fx
        c11 = D[x0, y0 + 1, z0 + 1] * (1 - fx) + D[x0 + 1, y0 + 1, z0 + 1] * fx
        return (c00 * (1 - fy) + c10 * fy) * (1 - fz) + (c01 * (1 - fy) + c11 * fy) * fz

    def grad(self, P, e=0.003):
        P = np.asarray(P, float)
        g = np.stack([self(P + d) - self(P - d) for d in (np.array([e, 0, 0]), np.array([0, e, 0]), np.array([0, 0, e]))], -1)
        return _norm(g)


def _smooth_along(a, passes=DRAPE_SMOOTH):
    """Smooth per-point values (N, NP, ...) along each strand; the root keeps its value."""
    for _ in range(passes):
        b = a.copy()
        b[:, 1:-1] = 0.25 * a[:, :-2] + 0.5 * a[:, 1:-1] + 0.25 * a[:, 2:]
        b[:, -1] = 0.5 * (a[:, -1] + a[:, -2])
        a = b
    return a


def _blur_points(X, v, sigma=DRAPE_BLUR, voxel=DRAPE_BLUR_VOXEL):
    """Values v at points X (M, 3) averaged over the points around each one (gaussian, sigma m): splatted on a voxel
    grid, blurred, read back trilinearly."""
    lo = X.min(0) - 3 * sigma
    n = np.ceil((X.max(0) + 3 * sigma - lo) / voxel).astype(int) + 2
    g = (X - lo) / voxel
    i = np.floor(g).astype(int)
    f = g - i
    num = np.zeros(n)
    den = np.zeros(n)
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                wt = ((f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1])
                      * (f[:, 2] if dz else 1 - f[:, 2]))
                idx = (i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz)
                np.add.at(num, idx, wt * v)
                np.add.at(den, idx, wt)
    r = int(np.ceil(3 * sigma / voxel))
    ker = np.exp(-0.5 * (np.arange(-r, r + 1) * voxel / sigma) ** 2)
    ker /= ker.sum()
    for ax in range(3):
        num = np.apply_along_axis(lambda a: np.convolve(a, ker, mode='same'), ax, num)
        den = np.apply_along_axis(lambda a: np.convolve(a, ker, mode='same'), ax, den)
    out = np.zeros(len(X))
    wsum = np.zeros(len(X))
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                wt = ((f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1])
                      * (f[:, 2] if dz else 1 - f[:, 2]))
                idx = (i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz)
                out += wt * num[idx]
                wsum += wt * den[idx]
    return out / np.maximum(wsum, 1e-12)


def drape(k, P, h, field):
    """Posed strands (N, NP, 3): the hair in front of the ears lies against the head (slid along the photo camera's
    rays), the lowest layer hangs close to the neck at the sides, the outer layers' ends behind the ears tuck in."""
    N = len(P)
    flat = P.reshape(-1, 3).copy()
    lay = np.clip((np.repeat(h, NP) - 0.46) / 0.54, 0.0, 1.0)
    uv0, _ = C.project(flat)
    # 1. in front: along the photo camera's rays (below DRAPE_SEAM_Z as before, above it see "Seams")
    d = field(flat)

    def limit(q, lay_q, d0):
        hi = H._ss(DRAPE_ZMID[0], DRAPE_ZMID[1], q[:, 2])
        lim = ((DRAPE_LOW[0] + (DRAPE_LOW[1] - DRAPE_LOW[0]) * lay_q) * (1 - hi)
               + (DRAPE_HIGH[0] + (DRAPE_HIGH[1] - DRAPE_HIGH[0]) * lay_q) * hi)
        w = (H._ss(DRAPE_Z[1], DRAPE_Z[0], q[:, 2]) * H._ss(DRAPE_Y[1], DRAPE_Y[0], q[:, 1])
             * H._ss(NAPE_Z[0] - 0.02, NAPE_Z[0], q[:, 2])
             * H._ss(DRAPE_AZ[1], DRAPE_AZ[0], np.abs(H.azel(k, q)[0])))
        return lim + (1.0 - w) * np.maximum(d0 - lim, 0.0), w

    ray = _norm(flat - C.CAM_CHAR)
    step = 0.001

    def march(sel, lim_at):
        """Slide of the points sel along their rays until within lim_at(q, i) of the head (or to the ray's closest
        approach)."""
        best_s, best_d = np.zeros(len(sel)), d[sel].copy()
        prev = d[sel] - lim_at(flat[sel], np.arange(len(sel)))
        done = np.zeros(len(sel), bool)
        for si in np.arange(step, 0.1201, step):
            act = np.nonzero(~done)[0]
            if not len(act):
                break
            q = flat[sel[act]] + ray[sel[act]] * si
            dq = field(q)
            gap = dq - lim_at(q, act)
            hit = gap <= 0.0
            frac = prev[act][hit] / np.maximum(prev[act][hit] - gap[hit], 1e-9)
            best_s[act[hit]] = si - step + step * np.clip(frac, 0.0, 1.0)
            done[act[hit]] = True
            better = ~hit & (dq < best_d[act])
            best_s[act[better]], best_d[act[better]] = si, dq[better]
            # a ray that has passed its closest approach by 3 cm will not come back
            done[act[~hit & (dq > best_d[act] + 0.03)]] = True
            prev[act] = gap
        out = np.zeros(len(flat))
        out[sel] = best_s
        return out

    # beside the face (below DRAPE_SEAM_Z): the limit where the point starts, rays that cannot reach it go to their
    # closest approach (the curtain in front of the ear recedes on a diagonal toward the ear, with loose ends on the
    # temple, as in the profile photos)
    hi0 = H._ss(DRAPE_ZMID[0], DRAPE_ZMID[1], flat[:, 2])
    lim_s = ((DRAPE_LOW[0] + (DRAPE_LOW[1] - DRAPE_LOW[0]) * lay) * (1 - hi0)
             + (DRAPE_HIGH[0] + (DRAPE_HIGH[1] - DRAPE_HIGH[0]) * lay) * hi0)
    w_s = (H._ss(DRAPE_Z[1], DRAPE_Z[0], flat[:, 2]) * H._ss(DRAPE_Y[1], DRAPE_Y[0], flat[:, 1])
           * H._ss(NAPE_Z[0] - 0.02, NAPE_Z[0], flat[:, 2]))
    lim_s = lim_s + (1.0 - w_s) * 0.08
    seam = H._ss(DRAPE_SEAM_Z[0], DRAPE_SEAM_Z[1], flat[:, 2])
    sel_s = np.nonzero((d > lim_s) & (seam < 0.999))[0]
    slide_low = march(sel_s, lambda q, i: lim_s[sel_s[i]])
    # above (the seams behind the temples): the limit where the point arrives, fading out toward the side
    lim0, w0 = limit(flat, lay, d)
    sel = np.nonzero((d > lim0 + 1e-4) & (w0 > 1e-3) & (seam > 0.001))[0]
    slide = march(sel, lambda q, i: limit(q, lay[sel[i]], d[sel[i]])[0])
    if DRAPE_BLUR > 0:
        own = slide
        slide = _blur_points(flat, own)
        # a point given more slide than its own stops before it comes closer to the head than the inner layer's limit
        # (beside the face, past that its ray runs behind the cheek: the photo would lose that hair)
        over = np.nonzero(slide > own + 1e-4)[0]
        stop = slide[over].copy()
        open_ = np.ones(len(over), bool)
        for si in np.arange(0.0, float(stop.max(initial=0.0)) + step, step):
            act = np.nonzero(open_ & (stop > si))[0]
            if not len(act):
                break
            close = field(flat[over[act]] + ray[over[act]] * si) < DRAPE_LOW[0]
            stop[act[close]] = np.maximum(own[over[act[close]]], si - step)
            open_[act[close]] = False
        slide[over] = stop
    slide = slide_low * (1.0 - seam) + slide * seam
    slide = _smooth_along(slide.reshape(N, NP)).reshape(-1)
    flat += ray * slide[:, None]
    moved = slide > 0.001
    uv1, _ = C.project(flat)
    drift = float(np.abs(uv1 - uv0).max())
    # 2. below the ears: inside the photo's outline of the person
    import OpenImageIO as oiio
    mask = oiio.ImageBuf(str(tt.KM / 'reference' / 'masks' / 'person.png')).get_pixels(oiio.FLOAT)[..., 0] > 0.5
    mh, mw = mask.shape
    uv, depth = C.project(flat)
    low = H._ss(NAPE_Z[1], NAPE_Z[0], flat[:, 2])
    iu, iv = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
    inimg = (iu >= 0) & (iu < mw) & (iv >= 0) & (iv < mh)
    s2 = np.nonzero(inimg & (low > 0.02) & ~mask[np.clip(iv, 0, mh - 1), np.clip(iu, 0, mw - 1)])[0]
    u_mid = C.project(np.array([[k.x0, 0.0, 1.56]]))[0][0, 0]
    sgn = -np.sign(uv[s2, 0] - u_mid)
    shift = np.zeros(len(s2))
    found = np.zeros(len(s2), bool)
    for i in range(1, NAPE_SEARCH_PX + 1):
        uu = np.clip(iu[s2] + (sgn * i).astype(int), 0, mw - 1)
        hit = ~found & mask[iv[s2], uu]
        shift[hit] = i + NAPE_INSIDE_PX
        found |= hit
    pull = np.zeros_like(flat)
    pull[s2, 0] = sgn * shift * depth[s2] / C.CAM_F_PX * low[s2]
    pull = _smooth_along(pull.reshape(N, NP, 3), passes=3).reshape(-1, 3)
    flat += pull
    n_nape = len(s2)
    # 3. behind the ears the ends of the outer layers tuck in toward the head, into the longer layers under them (TUCK)
    Pn = flat.reshape(N, NP, 3)
    seg = np.linalg.norm(np.diff(Pn, axis=1), axis=-1)
    to_tip = np.concatenate([np.cumsum(seg[:, ::-1], 1)[:, ::-1], np.zeros((N, 1))], 1)       # (N, NP)
    wt = (_ss(TUCK_LEN, 0.0, to_tip) * _ss(*HEM_H, h)[:, None]).reshape(-1)
    wt = wt * _ss(HEM_Y[0], HEM_Y[1], flat[:, 1]) * _ss(TUCK_Z[1], TUCK_Z[0], flat[:, 2])
    tk = np.nonzero(wt > 1e-3)[0]
    dk = field(flat[tk])
    flat[tk] -= field.grad(flat[tk]) * (TUCK * wt[tk] * np.maximum(dk - TUCK_TO, 0.0))[:, None]
    log(f'drape: {int(moved.sum())} points slid back along the photo rays (mean {slide[moved].mean() * 1000:.1f} mm, '
        f'photo drift {drift:.2f} px), {n_nape} points outside the photo outline moved in')
    return flat.reshape(N, NP, 3)


def collide(P, head, hood):
    """Posed strands: roots onto the scalp, every point outside KM_Head, strands stopped at the hood."""
    t0 = time.time()
    bvh = H._bvh_world(head)
    N = len(P)
    tfrac = np.linspace(0.0, 1.0, NP)
    clear = HEAD_CLEAR[0] + (HEAD_CLEAR[1] - HEAD_CLEAR[0]) * np.clip(tfrac / 0.15, 0.0, 1.0)
    flat = P.reshape(-1, 3)
    moved = 0
    find = bvh.find_nearest
    for i in range(len(flat)):
        j = i % NP
        loc, nrm, _, d = find(flat[i], 0.02)
        if loc is None:
            continue
        v = Vector(flat[i]) - loc
        inside = v.dot(nrm) < 0.0
        if j == 0:
            flat[i] = loc + nrm * clear[0]
        elif inside or d < clear[j]:
            flat[i] = loc + nrm * clear[j]
            moved += 1
    P = flat.reshape(N, NP, 3)
    cut = np.full(N, NP)
    if hood is not None:
        hb = H._bvh_world(hood)
        low = np.nonzero((P[:, :, 2] < 1.63).any(1))[0]
        for n in low:
            for j in range(1, NP):
                if P[n, j, 2] >= 1.63:
                    continue
                loc, nrm, _, d = hb.find_nearest(P[n, j], 0.03)
                if loc is not None and ((Vector(P[n, j]) - loc).dot(nrm) < 0.0 or d < HOOD_CLEAR):
                    cut[n] = j
                    break
    t_end = np.clip((cut - 0.5) / (NP - 1), 0.0, 1.0)
    P = _resample_many(P, t_end)
    log(f'collide: {moved} points pushed off the head, {int((cut < NP).sum())} strands stopped at the hood '
        f'({time.time() - t0:.1f} s)')
    return P, cut >= 2


def hair_material(name='Hair strands'):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    bsdf = nt.nodes.new('ShaderNodeBsdfHairPrincipled')
    bsdf.model = 'CHIANG'
    bsdf.parametrization = 'MELANIN'
    tone = nt.nodes.new('ShaderNodeAttribute')
    tone.attribute_type = 'GEOMETRY'
    tone.attribute_name = 'tone'
    mr = nt.nodes.new('ShaderNodeMapRange')              # per-clump tone 0.55..1.55 -> a small melanin spread
    mr.inputs['From Min'].default_value = 0.55
    mr.inputs['From Max'].default_value = 1.55
    mr.inputs['To Min'].default_value = 0.99
    mr.inputs['To Max'].default_value = 0.955
    nt.links.new(tone.outputs['Fac'], mr.inputs['Value'])
    nt.links.new(mr.outputs['Result'], bsdf.inputs['Melanin'])
    bsdf.inputs['Melanin Redness'].default_value = 0.55
    bsdf.inputs['Roughness'].default_value = 0.26
    bsdf.inputs['Radial Roughness'].default_value = 0.30
    bsdf.inputs['Coat'].default_value = 0.0
    bsdf.inputs['IOR'].default_value = 1.45
    bsdf.inputs['Random Color'].default_value = 0.10
    bsdf.inputs['Random Roughness'].default_value = 0.12
    # black hair under a large soft light: part of the sheen is absorbed (the photos show near-black hair)
    dark = nt.nodes.new('ShaderNodeBsdfDiffuse')
    dark.inputs['Color'].default_value = (0.0, 0.0, 0.0, 1.0)
    mix = nt.nodes.new('ShaderNodeMixShader')
    mix.inputs['Fac'].default_value = SHEEN
    nt.links.new(dark.outputs['BSDF'], mix.inputs[1])
    nt.links.new(bsdf.outputs['BSDF'], mix.inputs[2])
    nt.links.new(mix.outputs['Shader'], out.inputs['Surface'])
    return mat


def scalp_attribute(k, head):
    """km_scalp on KM_Head: 1 inside the hairline (not on the ears), 0 on the face and neck."""
    me = head.data
    n = len(me.vertices)
    co = np.zeros(n * 3)
    me.vertices.foreach_get('co', co)
    M = np.asarray(head.matrix_world)
    P = H.unposed(k, co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3])
    az, el = H.azel(k, P)
    scalp = C.smoothstep(-2.5, 2.5, el - H.hairline_el(az))
    for start, end, _ in (head.get('km_ear_vertex_ranges') or []):
        scalp[int(start):int(end)] = 0.0
    at = me.attributes.get('km_scalp') or me.attributes.new('km_scalp', 'FLOAT', 'POINT')
    at.data.foreach_set('value', scalp.astype(np.float32))
    for slot in head.material_slots:
        mat = slot.material
        if mat is None or mat.node_tree is None or mat.get('km_scalp_patched'):
            continue
        nt = mat.node_tree
        bsdf = next((nd for nd in nt.nodes if nd.type == 'BSDF_PRINCIPLED'), None)
        if bsdf is None:
            continue
        attr = nt.nodes.new('ShaderNodeAttribute')
        attr.attribute_type = 'GEOMETRY'
        attr.attribute_name = 'km_scalp'
        col = bsdf.inputs['Base Color']
        mix = nt.nodes.new('ShaderNodeMix')
        mix.data_type = 'RGBA'
        mix.blend_type = 'MIX'
        nt.links.new(attr.outputs['Fac'], mix.inputs['Factor'])
        if col.is_linked:
            nt.links.new(col.links[0].from_socket, mix.inputs['A'])
        else:
            mix.inputs['A'].default_value = col.default_value
        mix.inputs['B'].default_value = (*SCALP_RGB, 1.0)
        nt.links.new(mix.outputs['Result'], col)
        for sock, val in (('Roughness', 0.85), ('Specular IOR Level', 0.15)):
            s_in = bsdf.inputs[sock]
            m2 = nt.nodes.new('ShaderNodeMix')
            m2.data_type = 'FLOAT'
            nt.links.new(attr.outputs['Fac'], m2.inputs['Factor'])
            if s_in.is_linked:
                nt.links.new(s_in.links[0].from_socket, m2.inputs['A'])
            else:
                m2.inputs['A'].default_value = s_in.default_value
            m2.inputs['B'].default_value = val
            nt.links.new(m2.outputs['Result'], s_in)
        mat['km_scalp_patched'] = True
    return scalp


def build(collection, n_roots=N_ROOTS, seed=SEED):
    """Grow the strand hair in the current scene (KM_Head and KM_Hoodie at rest). Returns the Curves object."""
    t0 = time.time()
    k, head, hood = context()
    G, info, traced = guides(k, hood)
    P, h, tone, crisp, rng, g0 = children(k, G, info, n_roots, seed)
    P, keep = clip_by_photo_rules(k, P, h, rng, crisp, clump=g0)
    P, tone, h = P[keep], tone[keep], h[keep]
    n_reg = len(P)
    Pt, ht, tt_ = traced_bundles(k, traced, rng)
    if len(Pt):
        Pt, keep_t = clip_by_photo_rules(k, Pt, ht, rng)
        P = np.concatenate([P, Pt[keep_t]])
        tone = np.concatenate([tone, tt_[keep_t]])
        h = np.concatenate([h, ht[keep_t]])
    N = len(P)
    P = H.posed(k, P.reshape(-1, 3)).reshape(N, NP, 3)
    P = drape(k, P, h, HeadField(head))
    P, keep = collide(P, head, hood)
    P, tone = P[keep], tone[keep]
    N = len(P)
    length = np.linalg.norm(np.diff(P, axis=1), axis=2).sum(1)
    ok = length > 0.004
    P, tone, length = P[ok], tone[ok], length[ok]
    N = len(P)
    cu = bpy.data.hair_curves.new(NAME)
    cu.add_curves([NP] * N)
    cu.points.foreach_set('position', P.astype(np.float32).ravel())
    tfrac = np.linspace(0.0, 1.0, NP)
    rad = (RADIUS[0] + (RADIUS[1] - RADIUS[0]) * tfrac ** 1.5)[None, :] * np.ones((N, 1))
    cu.points.foreach_set('radius', rad.astype(np.float32).ravel())
    at = cu.attributes.new('tone', 'FLOAT', 'CURVE')
    at.data.foreach_set('value', np.clip(tone, 0.4, 1.7).astype(np.float32))
    cu.materials.append(hair_material())
    ob = bpy.data.objects.new(NAME, cu)
    collection.objects.link(ob)
    scalp_attribute(k, head)
    build.stats = dict(strands=N, from_roots=n_reg, traced=N - n_reg if N > n_reg else 0, points=N * NP,
                       length_cm=[round(float(v) * 100, 1) for v in np.percentile(length, [5, 50, 95])],
                       seconds=round(time.time() - t0, 1))
    log(f'{NAME}: {build.stats}')
    return ob
