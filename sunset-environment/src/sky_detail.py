"""High-resolution sky inset for the viewable band (v4).

The dome texture (sky_dome.png, 4096 x 2048 over 180 x 102 deg) holds ~22 px/deg. The website
view shows ~41 px/deg (42 mm, 1920 px; more on HiDPI screens) and the photo has 46 px/deg, so the
v3 sky read soft and painterly at 1:1. This module adds a second camera-only sky patch in front of
the dome, covering the band the web camera can see (azimuth +-48 deg, elevation -1.5..31 deg) at
~43 px/deg:

    inset = up(dome) * exp(detail)       (in linear light; detail is a log-domain high-pass)

* up(dome): the dome texture resampled with Catmull-Rom at the inset's texels, so where the detail
  is zero the inset equals the dome (the detail fades out within EDGE_FADE of the inset border:
  no seam).
* detail inside the photo's footprint: the photo's own fine cloud structure, i.e. what the dome lost
  (the photo minus its low-pass at the dome's resolution). Since the dome holds the photo itself
  there, this restores the real clouds at full resolution.
* detail elsewhere (and in the person hole): patch-based detail transfer. For each 32 px output
  patch the most similar photo patch (by its low-pass structure and colour, the content the dome
  carries) donates its high-pass; overlapping patches are blended with raised-cosine weights.

The person and ground pixels of the photo are never sampled (the cached exemplar has them masked).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

_SRC = str(Path(__file__).resolve().parent)
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
import common as C  # noqa: E402
import sky as S  # noqa: E402

DETAIL_NAME = 'sky_detail.png'
OBJECT_NAME = 'Sky detail inset'
AZ_HALF = math.radians(48.0)
EL0, EL1 = math.radians(-1.5), math.radians(31.0)
W = 4096
H = int(round(W * (EL1 - EL0) / (2 * AZ_HALF) / 16)) * 16     # 1392: square texels
EDGE_FADE = math.radians(2.0)
PATCH, STRIDE = 32, 16
LOWPASS_SIGMA = 2.5          # photo px: the dome's effective blur vs the photo (fitted: rmse minimum 2.5-3)
DETAIL_GAIN = 1.0
SYNTH_GAIN = 1.35            # overlapping raised-cosine blends of unrelated patches lose ~1/sqrt(2) of the amplitude
SEED = 4242


# ------------------------------------------------------------------ helpers
def _gauss_blur(a, sigma):
    if sigma <= 0:
        return a
    r = int(math.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2); k /= k.sum()
    out = a
    for axis in (0, 1):
        pad = [(0, 0)] * out.ndim; pad[axis] = (r, r)
        p = np.pad(out, pad, mode='reflect')
        acc = np.zeros_like(out)
        for i, w in enumerate(k):
            sl = [slice(None)] * out.ndim
            sl[axis] = slice(i, i + out.shape[axis])
            acc += w * p[tuple(sl)]
        out = acc
    return out


def _norm_blur(a, valid, sigma):
    w = _gauss_blur(valid.astype(np.float64), sigma)
    s = _gauss_blur(a * valid[..., None] if a.ndim == 3 else a * valid, sigma)
    return s / np.maximum(w[..., None] if a.ndim == 3 else w, 1e-6), w


def _cubic_w(t):
    """Catmull-Rom weights for fractional offset t (array) -> (4, ...)."""
    t2, t3 = t * t, t * t * t
    return np.stack([-0.5 * t3 + t2 - 0.5 * t, 1.5 * t3 - 2.5 * t2 + 1, -1.5 * t3 + 2 * t2 + 0.5 * t, 0.5 * t3 - 0.5 * t2])


def _bicubic(img, x, y):
    """Sample img (h, w, c) at float pixel coords x (cols) and y (rows), edge-clamped."""
    h, w = img.shape[:2]
    x0 = np.floor(x).astype(int); y0 = np.floor(y).astype(int)
    wx = _cubic_w(x - x0); wy = _cubic_w(y - y0)
    out = np.zeros(x.shape + img.shape[2:])
    for j in range(4):
        yy = np.clip(y0 - 1 + j, 0, h - 1)
        row = np.zeros_like(out)
        for i in range(4):
            xx = np.clip(x0 - 1 + i, 0, w - 1)
            row += wx[i][..., None] * img[yy, xx]
        out += wy[j][..., None] * row
    return out


def _bilinear(img, x, y):
    h, w = img.shape[:2]
    x0 = np.clip(np.floor(x).astype(int), 0, w - 2); y0 = np.clip(np.floor(y).astype(int), 0, h - 2)
    tx = np.clip(x - x0, 0, 1); ty = np.clip(y - y0, 0, 1)
    if img.ndim == 3:
        tx = tx[..., None]; ty = ty[..., None]
    return ((img[y0, x0] * (1 - tx) + img[y0, x0 + 1] * tx) * (1 - ty)
            + (img[y0 + 1, x0] * (1 - tx) + img[y0 + 1, x0 + 1] * tx) * ty)


def inset_grid():
    """(az, el) in radians of every inset texel centre, shape (H, W); row 0 = top (EL1)."""
    az = -AZ_HALF + (np.arange(W) + 0.5) / W * 2 * AZ_HALF
    el = EL1 - (np.arange(H) + 0.5) / H * (EL1 - EL0)
    return np.meshgrid(az, el)


# ------------------------------------------------------------------ texture
def _features(lowlog, ys, xs, size=PATCH, cells=8):
    """Patch descriptors from a low-pass log image: cells x cells block means of the log-luminance
    (mean-removed) + the mean log colour. ys, xs: patch top-left corners."""
    lum = lowlog @ np.array([0.2126, 0.7152, 0.0722])
    b = size // cells
    # integral image for fast block sums
    ii = np.pad(lum, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    ic = [np.pad(lowlog[..., c], ((1, 0), (1, 0))).cumsum(0).cumsum(1) for c in range(3)]
    f = np.zeros((len(ys), cells * cells))
    k = 0
    for cy in range(cells):
        for cx in range(cells):
            y0 = ys + cy * b; x0 = xs + cx * b
            f[:, k] = (ii[y0 + b, x0 + b] - ii[y0, x0 + b] - ii[y0 + b, x0] + ii[y0, x0]) / (b * b)
            k += 1
    mean_l = f.mean(1, keepdims=True)
    col = np.stack([(c[ys + size, xs + size] - c[ys, xs + size] - c[ys + size, xs] + c[ys, xs]) / (size * size)
                    for c in ic], 1)
    return f - mean_l, col


def build_detail(verbose=True):
    rng = np.random.default_rng(SEED)
    AZ, EL = inset_grid()
    # 1. the dome, resampled at the inset texels (display sRGB -> linear -> log)
    dome = C.read_image(C.tex_path(S.DOME_NAME))[..., :3].astype(np.float64)
    dh, dw = dome.shape[:2]
    du = S._dome_u(AZ); dv = S._dome_v(EL)
    base = np.clip(_bicubic(dome, du * dw - 0.5, (1 - dv) * dh - 0.5), 0, 1)
    base_log = np.log(C.srgb_to_linear(base) + 1e-4)
    # 2. photo detail (log high-pass) and its low-pass (what the dome carries)
    prgb, pvalid = S.load_exemplar()
    plog = np.log(C.srgb_to_linear(prgb) + 1e-4)
    plow, _ = _norm_blur(plog, pvalid, LOWPASS_SIGMA)
    pdet = (plog - plow) * pvalid[..., None]
    # source mask: valid and away from the hole edges (no person / hill fringe)
    src_ok = _gauss_blur(pvalid.astype(np.float64), 2.0) > 0.995
    # 3. detail at the photo's own footprint
    px = S.PHOTO_CX + AZ * S.PHOTO_F
    py = S.PHOTO_HY - EL * S.PHOTO_F
    ph, pw = pvalid.shape
    inside = (px >= 0) & (px <= pw - 1) & (py >= 0) & (py <= ph - 1)
    w_photo = np.where(inside, _bilinear(src_ok.astype(np.float64), np.clip(px, 0, pw - 1), np.clip(py, 0, ph - 1)), 0.0)
    w_photo = np.clip((w_photo - 0.5) * 2, 0, 1)
    w_photo = _gauss_blur(w_photo, 6.0)                   # soft transition to the synthesized detail
    det_photo = np.where(inside[..., None], _bilinear(pdet, np.clip(px, 0, pw - 1), np.clip(py, 0, ph - 1)), 0.0)
    # 4. patch-based detail transfer everywhere (used outside the photo and in its holes)
    #    candidates: fully valid photo patches (stride 4); low-pass features of both sides
    cy, cx = np.mgrid[0:ph - PATCH - 1:4, 0:pw - PATCH - 1:4]
    cy, cx = cy.ravel(), cx.ravel()
    ok_int = np.pad((~src_ok).astype(np.float64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    bad = ok_int[cy + PATCH, cx + PATCH] - ok_int[cy, cx + PATCH] - ok_int[cy + PATCH, cx] + ok_int[cy, cx]
    keep = bad < 0.5
    cy, cx = cy[keep], cx[keep]
    cf, cc = _features(plow, cy, cx)
    base_low = _gauss_blur(base_log, 1.0)
    oy, ox = np.mgrid[0:H - PATCH + 1:STRIDE, 0:W - PATCH + 1:STRIDE]
    oy, ox = oy.ravel(), ox.ravel()
    of, oc = _features(base_low, oy, ox)
    if verbose:
        print(f'[sky detail] {len(cy)} source patches, {len(oy)} output patches', flush=True)
    win = np.sin(np.pi * (np.arange(PATCH) + 0.5) / PATCH) ** 2
    win2 = win[:, None] * win[None, :]
    acc = np.zeros((H, W, 3)); wacc = np.zeros((H, W))
    cf2 = (cf * cf).sum(1); cc2 = (cc * cc).sum(1); cc_w = 6.0
    for s0 in range(0, len(oy), 1024):
        sl = slice(s0, s0 + 1024)
        d = (of[sl] * of[sl]).sum(1)[:, None] + cf2[None] - 2 * of[sl] @ cf.T
        d += cc_w * ((oc[sl] * oc[sl]).sum(1)[:, None] + cc2[None] - 2 * oc[sl] @ cc.T)
        # pick among the 3 best at random (no repeated motif)
        best3 = np.argpartition(d, 3, axis=1)[:, :3]
        pick = best3[np.arange(best3.shape[0]), rng.integers(0, 3, best3.shape[0])]
        for k, j in enumerate(pick):
            y0, x0 = oy[s0 + k], ox[s0 + k]
            sy, sx = cy[j], cx[j]
            acc[y0:y0 + PATCH, x0:x0 + PATCH] += pdet[sy:sy + PATCH, sx:sx + PATCH] * win2[..., None]
            wacc[y0:y0 + PATCH, x0:x0 + PATCH] += win2
    det_syn = acc / np.maximum(wacc, 1e-6)[..., None]
    # 5. combine, fade at the inset border, apply
    detail = det_photo * w_photo[..., None] + SYNTH_GAIN * det_syn * (1 - w_photo[..., None])
    edge = np.minimum.reduce([AZ + AZ_HALF, AZ_HALF - AZ, EL - EL0, EL1 - EL]) / EDGE_FADE
    fade = np.clip(edge, 0, 1) ** 2 * (3 - 2 * np.clip(edge, 0, 1))
    out_log = base_log + DETAIL_GAIN * detail * fade[..., None]
    out = C.linear_to_srgb(np.clip(np.exp(out_log) - 1e-4, 0, 1))
    stats = {'photo_detail_std': float(pdet[src_ok].std()), 'synth_detail_std': float(det_syn.std()),
             'photo_weight_mean': float(w_photo.mean())}
    return out, stats


def generate(force=False, verbose=True):
    path = C.tex_path(DETAIL_NAME)
    if path.exists() and not force:
        return path
    out, stats = build_detail(verbose)
    rng = np.random.default_rng(SEED + 1)
    C.save_image(DETAIL_NAME, S._dither_srgb(out, rng))
    if verbose:
        print(f'[sky detail] {DETAIL_NAME} {W}x{H}: {stats}', flush=True)
    return path


# ------------------------------------------------------------------ mesh / object
def inset_mesh(name=OBJECT_NAME, radius=5990.0, n_az=96, n_el=33):
    """Inward-facing sphere patch with linear (az, el) UVs over the inset's extent."""
    az = np.linspace(-AZ_HALF, AZ_HALF, n_az + 1)
    el = np.linspace(EL0, EL1, n_el + 1)
    A, E = np.meshgrid(az, el)
    verts = np.stack([np.cos(E) * np.sin(A), np.cos(E) * np.cos(A), np.sin(E)], -1).reshape(-1, 3) * radius
    uv_v = np.stack([(A + AZ_HALF) / (2 * AZ_HALF), (E - EL0) / (EL1 - EL0)], -1).reshape(-1, 2)
    faces, uvs = [], []
    for j in range(n_el):
        for i in range(n_az):
            a = j * (n_az + 1) + i
            f = (a, a + 1, a + n_az + 2, a + n_az + 1)
            faces.append(f)
            uvs += [tuple(uv_v[k]) for k in f]
    me = C.mesh_from_arrays(name, verts, faces, uvs=np.array(uvs), smooth=False)
    p = me.polygons[len(me.polygons) // 2]
    if np.dot(np.array(p.normal), np.array(p.center)) > 0:
        me.flip_normals()
    return me


def build_inset(collection=None):
    import bpy
    generate()
    old = bpy.data.objects.get(OBJECT_NAME)
    if old is not None:
        bpy.data.objects.remove(old, do_unlink=True)
    me = inset_mesh()
    mat = C.unlit_material('Sky detail', DETAIL_NAME)
    for n in mat.node_tree.nodes:
        if n.type == 'TEX_IMAGE':
            n.extension = 'EXTEND'
            n.interpolation = 'Linear'
    me.materials.append(mat)
    obj = C.object_from_mesh(OBJECT_NAME, me, collection)
    obj.visible_camera = True
    for attr in ('visible_diffuse', 'visible_glossy', 'visible_transmission',
                 'visible_volume_scatter', 'visible_shadow'):
        setattr(obj, attr, False)
    obj.pass_index = 1          # no aerial haze on the sky (post.py ID mask), like the dome
    return obj


if __name__ == '__main__':   # standalone: <blender-python> sky_detail.py [--force]
    generate(force='--force' in sys.argv)
