"""Export the webhair groom (grown on the website's unrefined head) for kylemodel/web/strand_hair.js.

  Blender -b turntable/build/webhair/blend/webhair-groom.blend --python-exit-code 1 \
      --python kylemodel/tools/webhair/export_web_strands.py -- [--out kylemodel/web/strands] [--n 32768] [--np 12]
      [--gate kylemodel/build/verify/port/hair/gate]

What goes out (kylemodel/web/strands/strands.json + strands.bin, little-endian, arrays back to back in this order):
  pos    uint16 x3 per point  - glTF model frame (Y up, m; Blender (x, y, z) -> (x, z, -y)), quantised over header.bbox
  ao     uint8 per point      - sqrt(sky visibility) x 255: cosine-weighted hemisphere around the hair normal (the radial
                                direction from header.head_centre made perpendicular to the strand), transmittance
                                through the FULL groom's hair density (all ~87k strands) and opaque head / hood / tee
  wneck  uint8 per point      - neck share x 255 (the rest follows 'head'): the nearest KM_Head vertex's neck+chest
                                weight (as hair.neck_weights does for the cards), 0 on the scalp, non-decreasing to the tip
  tone   uint8 per strand     - the groom's tone (melanin driver, 0.4..1.7) mapped to 0..255
  width  uint8 per strand     - how many real strands this one stands for (local thinning ratio) x 32
Strands are ordered so that every prefix is spatially even (stratified by root cell); the face-framing strands come
early (priority). Points per strand are resampled evenly along the arc length. Root = point 0.
"""
import json
import math
import sys
import time
from pathlib import Path

import bpy
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tt  # noqa: E402
import groom as G  # noqa: E402

sys.path.insert(0, str(tt.KM / 'src'))
import common as C  # noqa: E402
import hair as H  # noqa: E402

SEED = 9013
N_EXPORT = 32768
NPW = 12
PRIORITY = 2.5             # face-framing strands are this much more likely to be kept / come earlier
CELL = 0.008               # m: root cells for the stratified order
AO_DIRS = 64
AO_VOXEL = 0.002
AO_MAX = 0.30              # m: rays end here (beyond: open)
OPAQUE_SIGMA = 4000.0      # 1/m inside the head / within OPAQUE_SHELL of the hood and tee
OPAQUE_SHELL = 0.003
PHONE_PREFIX = 12288
VOL_VOXEL = 0.004          # m: the hair-volume texture for the coverage march (glTF frame)
VOL_MARGIN = 0.016
VOL_SIGMA0 = 50.0          # 1/m: log encoding  v = log1p(sigma / s0) / log1p(smax / s0)
VOL_SIGMA_MAX = 4000.0


def log(m):
    print(f'[export] {m}', flush=True)


def b2t(P):
    P = np.asarray(P)
    return np.stack([P[..., 0], P[..., 2], -P[..., 1]], -1)


def resample(P, n):
    """(N, m, 3) polylines -> (N, n, 3) evenly along the arc length; also lengths."""
    seg = np.linalg.norm(np.diff(P, axis=1), axis=2)
    cum = np.concatenate([np.zeros((len(P), 1)), np.cumsum(seg, 1)], 1)
    L = cum[:, -1]
    s = np.linspace(0.0, 1.0, n)[None, :] * L[:, None]
    out = np.empty((len(P), n, 3))
    for i in range(len(P)):
        for c in range(3):
            out[i, :, c] = np.interp(s[i], cum[i], P[i, :, c])
    return out, L


def mesh_tris(obj):
    dg = bpy.context.evaluated_depsgraph_get()
    oe = obj.evaluated_get(dg)
    me = oe.to_mesh()
    M = np.asarray(obj.matrix_world)
    co = np.zeros(len(me.vertices) * 3)
    me.vertices.foreach_get('co', co)
    co = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
    oe.to_mesh_clear()
    return co


def solid_grid(lo, n, voxel):
    """Opaque voxels: inside KM_Head, or within OPAQUE_SHELL of the hood / tee."""
    t = time.time()
    occ = np.zeros(n, bool)
    ax = [lo[i] + voxel * (np.arange(n[i]) + 0.5) for i in range(3)]
    for name, mode in ((C.OBJ_HEAD, 'inside'), (C.OBJ_HOODIE, 'shell'), (C.OBJ_TEE, 'shell')):
        ob = bpy.data.objects.get(name)
        if ob is None:
            continue
        bvh = H._bvh_world(ob)
        find = bvh.find_nearest
        V = mesh_tris(ob)
        blo, bhi = V.min(0) - 0.01, V.max(0) + 0.01
        ii = [np.nonzero((ax[i] >= blo[i]) & (ax[i] <= bhi[i]))[0] for i in range(3)]
        reach = voxel * 2.0 if mode == 'shell' else 0.05
        cnt = 0
        for i in ii[0]:
            x = ax[0][i]
            for j in ii[1]:
                y = ax[1][j]
                row = occ[i, j]
                for m in ii[2]:
                    loc, nrm, _, d = find((x, y, ax[2][m]), reach)
                    if loc is None:
                        continue
                    if mode == 'shell':
                        hit = d < OPAQUE_SHELL + 0.5 * voxel
                    else:
                        hit = (x - loc[0]) * nrm[0] + (y - loc[1]) * nrm[1] + (ax[2][m] - loc[2]) * nrm[2] < 0.0
                    if hit:
                        row[m] = True
                        cnt += 1
        log(f'opaque {name} ({mode}): {cnt} voxels')
    log(f'solid grid {tuple(n)} ({time.time() - t:.1f} s)')
    return occ


def hair_sigma(Pfull, radius, lo, n, voxel):
    """Extinction (1/m) of the full groom on the grid: sum over strand length x mean projected width (pi/4 x diameter)."""
    t = time.time()
    N, m, _ = Pfull.shape
    tfrac = np.linspace(0.0, 1.0, m)
    rad = radius[0] + (radius[1] - radius[0]) * tfrac ** 1.5
    acc = np.zeros(int(np.prod(n)))
    sub = 6
    for a in range(0, N, 8000):
        P = Pfull[a:a + 8000]
        A, B = P[:, :-1], P[:, 1:]
        seg = np.linalg.norm(B - A, axis=2)
        w = 0.5 * (rad[:-1] + rad[1:]) * 2.0 * (math.pi / 4.0)
        for k in range(sub):
            f = (k + 0.5) / sub
            Q = (A + (B - A) * f).reshape(-1, 3)
            val = (seg * w[None, :] / sub).reshape(-1)
            g = (Q - lo) / voxel - 0.5
            i0 = np.floor(g).astype(int)
            fr = g - i0
            for dx in (0, 1):
                for dy in (0, 1):
                    for dz in (0, 1):
                        ii = i0 + np.array([dx, dy, dz])
                        ok = np.all((ii >= 0) & (ii < n), 1)
                        wt = ((fr[:, 0] if dx else 1 - fr[:, 0]) * (fr[:, 1] if dy else 1 - fr[:, 1])
                              * (fr[:, 2] if dz else 1 - fr[:, 2]))
                        flat = np.ravel_multi_index(tuple(ii[ok].T), n)
                        acc += np.bincount(flat, weights=(wt * val)[ok], minlength=len(acc))
    sig = acc.reshape(n) / voxel ** 3
    # light blur (1 voxel): the field is an average over neighbouring strands
    for axis in range(3):
        sig = 0.25 * np.roll(sig, 1, axis) + 0.5 * sig + 0.25 * np.roll(sig, -1, axis)
    log(f'hair extinction grid {tuple(n)}: max {sig.max():.0f} /m, p99 of occupied {np.percentile(sig[sig > 1], 99):.0f} /m '
        f'({time.time() - t:.1f} s)')
    return sig


def cos_dirs(n, seed=3):
    """n cosine-weighted directions on the +z hemisphere (stratified, fixed)."""
    rng = np.random.default_rng(seed)
    k = int(round(math.sqrt(n)))
    u = (np.arange(k)[:, None] + rng.random((k, k))) / k
    v = (np.arange(k)[None, :] + rng.random((k, k))) / k
    u, v = u.ravel()[:n], v.ravel()[:n]
    r, ph = np.sqrt(u), 2 * math.pi * v
    return np.stack([r * np.cos(ph), r * np.sin(ph), np.sqrt(np.maximum(1 - u, 0))], -1)


def bake_ao(Pts, Nrm, sigma, lo, voxel):
    """Sky visibility per point: mean over cosine-weighted hemisphere rays of exp(-optical depth)."""
    t = time.time()
    n = np.array(sigma.shape)
    D = cos_dirs(AO_DIRS)
    # geometric steps from 1 mm to AO_MAX
    s_edges = [0.001]
    while s_edges[-1] < AO_MAX:
        s_edges.append(s_edges[-1] * 1.12 + 0.0008)
    s_edges = np.array(s_edges)
    s_mid = 0.5 * (s_edges[1:] + s_edges[:-1])
    ds = np.diff(s_edges)
    flat_sig = sigma.ravel()
    out = np.empty(len(Pts))
    # per-point frame
    up = np.where(np.abs(Nrm[:, 2:3]) < 0.9, np.array([[0, 0, 1.0]]), np.array([[1.0, 0, 0]]))
    T1 = G._norm(np.cross(up, Nrm))
    T2 = np.cross(Nrm, T1)
    CH = 1024
    for a in range(0, len(Pts), CH):
        p, n1, t1, t2 = Pts[a:a + CH], Nrm[a:a + CH], T1[a:a + CH], T2[a:a + CH]
        W = (D[None, :, 0:1] * t1[:, None] + D[None, :, 1:2] * t2[:, None] + D[None, :, 2:3] * n1[:, None])  # (c, K, 3)
        Q = p[:, None, None, :] + W[:, :, None, :] * s_mid[None, None, :, None]                            # (c, K, S, 3)
        g = np.floor((Q - lo) / voxel).astype(np.int32)
        ok = np.all((g >= 0) & (g < n), -1)
        g = np.clip(g, 0, n - 1)
        idx = (g[..., 0] * n[1] + g[..., 1]) * n[2] + g[..., 2]
        sv = np.where(ok, flat_sig[idx], 0.0)
        tau = (sv * ds[None, None, :]).sum(-1)
        out[a:a + CH] = np.exp(-tau).mean(1)
    log(f'AO: {len(Pts)} points x {AO_DIRS} rays x {len(s_mid)} steps ({time.time() - t:.1f} s); '
        f'p5/50/95 {np.round(np.percentile(out, [5, 50, 95]), 3).tolist()}')
    return out


def stratified_order(roots, prio, rng):
    cell = np.floor(roots / CELL).astype(np.int64)
    _, cid, cnt = np.unique(cell, axis=0, return_inverse=True, return_counts=True)
    cid = cid.ravel()
    # random rank inside each cell
    r = rng.random(len(roots))
    order = np.lexsort((r, cid))
    rank = np.empty(len(roots))
    starts = np.concatenate([[0], np.cumsum(np.bincount(cid))[:-1]])
    rank[order] = np.arange(len(roots)) - starts[cid[order]]
    key = (rank + rng.random(len(roots))) / cnt[cid] / prio
    return np.argsort(key, kind='stable'), cid


def splat(P3, w=None, H_=C.IMG_H, W_=C.IMG_W):
    """Photo-camera coverage of polylines (N, m, 3 character frame): every segment sampled at <= 0.3 px, 1 px wide."""
    cov = np.zeros(H_ * W_)
    N, m, _ = P3.shape
    for a in range(0, N, 4000):
        P = P3[a:a + 4000]
        uv, _ = C.project(P.reshape(-1, 3))
        uv = uv.reshape(len(P), m, 2)
        A, B = uv[:, :-1], uv[:, 1:]
        L = np.linalg.norm(B - A, axis=2).max()
        k = max(2, int(math.ceil(L / 0.3)) + 1)
        f = np.linspace(0, 1, k)
        Q = (A[:, :, None, :] + (B - A)[:, :, None, :] * f[None, None, :, None]).reshape(-1, 2)
        iu, iv = np.floor(Q[:, 0]).astype(int), np.floor(Q[:, 1]).astype(int)
        ok = (iu >= 0) & (iu < W_) & (iv >= 0) & (iv < H_)
        cov[np.unique(iv[ok] * W_ + iu[ok])] = 1.0
    return cov.reshape(H_, W_)


def main():
    a = tt.argv()
    opt = lambda k, d=None: (a[a.index(k) + 1] if k in a else d)
    out = Path(opt('--out', tt.KM / 'web' / 'strands'))
    gate = Path(opt('--gate', tt.KM / 'build' / 'verify' / 'port' / 'hair' / 'gate'))
    n_export = int(opt('--n', N_EXPORT))
    npw = int(opt('--np', NPW))
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    ob = bpy.data.objects[G.NAME]
    cu = ob.data
    N = len(cu.curves)
    P = np.zeros(len(cu.points) * 3, np.float32)
    cu.points.foreach_get('position', P)
    P = P.reshape(N, G.NP, 3).astype(float)
    M = np.asarray(ob.matrix_world)
    assert np.allclose(M, np.eye(4), atol=1e-6), 'strands are expected in the character frame'
    tone = np.zeros(N, np.float32)
    cu.attributes['tone'].data.foreach_get('value', tone)
    log(f'groom: {N} strands x {G.NP}')
    head = bpy.data.objects[C.OBJ_HEAD]
    k = H.ctx()

    # strands with a point deep inside the head (missed by collide's 2 cm search): dropped
    bvh = H._bvh_world(head)
    from mathutils import Vector
    deep = np.zeros(N, bool)
    for i, p in enumerate(P.reshape(-1, 3)):
        loc, nrm, _, d = bvh.find_nearest(p, 0.035)
        if loc is not None and (Vector(p) - loc).dot(nrm) < 0 and d > 0.001:
            deep[i // G.NP] = True
    log(f'dropped {int(deep.sum())} strands with a point >1 mm inside KM_Head')
    P, tone = P[~deep], tone[~deep]
    N = len(P)

    # hair density of the FULL groom + opaque body -> extinction grid
    lo = np.array([-0.20, -0.20, 1.30])
    hi = np.array([0.22, 0.22, 1.90])
    n = np.ceil((hi - lo) / AO_VOXEL).astype(int)
    sig = hair_sigma(P, np.array(G.RADIUS), lo, n, AO_VOXEL)
    # opaque: computed on a 3x coarser grid, then upsampled
    nc = np.ceil(n / 3).astype(int)
    occ_c = solid_grid(lo, nc, AO_VOXEL * 3)
    occ = np.repeat(np.repeat(np.repeat(occ_c, 3, 0), 3, 1), 3, 2)[:n[0], :n[1], :n[2]]
    sig_hair = sig
    sig = sig + OPAQUE_SIGMA * occ

    # which strands frame the face in the photo: any point in front of the forehead plane and below the crown
    front = (P[:, :, 1] < -0.035).any(1) & (P[:, :, 2] < 1.76).any(1)
    prio = np.where(front, PRIORITY, 1.0)
    order, cid = stratified_order(P[:, 0], prio, rng)
    sel = order[:n_export]
    # local thinning ratio per (cell, priority class) at the full export
    grp = cid * 2 + front.astype(int)
    full_c = np.bincount(grp, minlength=grp.max() + 1)
    kept_c = np.bincount(grp[sel], minlength=grp.max() + 1)
    ratio = full_c[grp[sel]] / np.maximum(kept_c[grp[sel]], 1)
    log(f'kept {len(sel)} of {N} strands ({len(sel) / N:.3f}); face-framing {int(front.sum())} -> {int(front[sel].sum())}; '
        f'ratio p5/50/95 {np.round(np.percentile(ratio, [5, 50, 95]), 2).tolist()}; prefix {PHONE_PREFIX}: face-framing '
        f'{int(front[order[:PHONE_PREFIX]].sum())}')

    Ps, Ls = resample(P[sel], npw)
    # hair normal for the AO hemisphere (and the shader): radial from the head centre, perpendicular to the strand
    hc = H.posed(k, k.O[None])[0]
    tan = G._norm(np.gradient(Ps, axis=1))
    rad = G._norm(Ps - hc)
    nh = rad - tan * np.sum(rad * tan, -1, keepdims=True)
    nlen = np.linalg.norm(nh, axis=-1, keepdims=True)
    nh = np.where(nlen > 0.2, nh / np.maximum(nlen, 1e-9), rad)
    ao = bake_ao(Ps.reshape(-1, 3), nh.reshape(-1, 3), sig, lo, AO_VOXEL).reshape(len(sel), npw)

    # neck share per point (nearest KM_Head vertex), 0 on the scalp, monotonic root -> tip
    from mathutils.kdtree import KDTree
    co, wh = H.head_neck_weights(head)
    kd = KDTree(len(co))
    for i, p in enumerate(co):
        kd.insert(p, i)
    kd.balance()
    flat = Ps.reshape(-1, 3)
    wn = np.array([wh[kd.find(p)[1]] for p in flat]).reshape(len(sel), npw)
    canon = H.unposed(k, flat).reshape(len(sel), npw, 3)
    wn = np.where(canon[..., 2] > 1.640, 0.0, wn)
    wn = np.maximum.accumulate(wn, axis=1)
    log(f'neck share: strands with any {int((wn.max(1) > 0.01).sum())}, tip p50/p95/max of those '
        f'{np.round(np.percentile(wn[wn.max(1) > 0.01, -1], [50, 95, 100]), 2).tolist() if (wn.max(1) > 0.01).any() else []}')

    # quantise in the glTF frame
    Pt = b2t(Ps)
    blo, bhi = Pt.reshape(-1, 3).min(0) - 1e-4, Pt.reshape(-1, 3).max(0) + 1e-4
    q = np.round((Pt - blo) / (bhi - blo) * 65535).astype(np.uint16)
    err = np.abs(q / 65535 * (bhi - blo) + blo - Pt).max()
    ao8 = np.round(np.sqrt(np.clip(ao, 0, 1)) * 255).astype(np.uint8)
    wn8 = np.round(np.clip(wn, 0, 1) * 255).astype(np.uint8)
    tone_s = tone[sel]
    tone8 = np.round((np.clip(tone_s, 0.4, 1.7) - 0.4) / 1.3 * 255).astype(np.uint8)
    width8 = np.round(np.clip(ratio * 32, 0, 255)).astype(np.uint8)
    out.mkdir(parents=True, exist_ok=True)
    blob = b''.join(x.tobytes() for x in (q.reshape(-1), ao8.reshape(-1), wn8.reshape(-1), tone8, width8))
    (out / 'strands.bin').write_bytes(blob)

    # hair-volume texture (glTF frame, x fastest): R = extinction (log-encoded), G = opaque (head / hood / tee)
    vlo = blo - VOL_MARGIN
    vn = np.ceil((bhi + VOL_MARGIN - vlo) / VOL_VOXEL).astype(int)
    gx, gy, gz = (vlo[i] + VOL_VOXEL * (np.arange(vn[i]) + 0.5) for i in range(3))
    Z, Y, X = np.meshgrid(gz, gy, gx, indexing='ij')                    # (nz, ny, nx): x fastest in memory
    Tq = np.stack([X, Y, Z], -1).reshape(-1, 3)
    Bq = np.stack([Tq[:, 0], -Tq[:, 2], Tq[:, 1]], -1)                  # Blender frame
    g = (Bq - lo) / AO_VOXEL - 0.5
    i0 = np.floor(g).astype(int)
    fr = g - i0
    sh = np.array(sig_hair.shape)
    val = np.zeros(len(Bq))
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                ii = np.clip(i0 + np.array([dx, dy, dz]), 0, sh - 1)
                wt = ((fr[:, 0] if dx else 1 - fr[:, 0]) * (fr[:, 1] if dy else 1 - fr[:, 1]) * (fr[:, 2] if dz else 1 - fr[:, 2]))
                val += wt * sig_hair[ii[:, 0], ii[:, 1], ii[:, 2]]
    gi = np.clip(np.floor((Bq - lo) / AO_VOXEL).astype(int), 0, sh - 1)
    solid = occ[gi[:, 0], gi[:, 1], gi[:, 2]]
    r8 = np.round(255 * np.log1p(np.clip(val, 0, VOL_SIGMA_MAX) / VOL_SIGMA0) / np.log1p(VOL_SIGMA_MAX / VOL_SIGMA0)).astype(np.uint8)
    vol = np.stack([r8, np.where(solid, 255, 0).astype(np.uint8)], -1)
    (out / 'strands_vol.bin').write_bytes(vol.tobytes())
    log(f'volume {vn.tolist()} @ {VOL_VOXEL * 1000:.0f} mm: {vol.nbytes / 1e6:.2f} MB, sigma p50/p99 of occupied '
        f'{np.round(np.percentile(val[val > 5], [50, 99]), 0).tolist()}, solid voxels {int(solid.sum())}')

    rig = bpy.data.objects.get(C.OBJ_RIG)
    bones = {}
    if rig is not None:
        Mr = np.asarray(rig.matrix_world)
        for b in rig.data.bones:
            if b.name in (C.BONE_HEAD, C.BONE_NECK, C.BONE_EYE_L, C.BONE_EYE_R, C.BONE_JAW):
                hd = Mr[:3, :3] @ np.array(b.head_local) + Mr[:3, 3]
                bones[b.name] = [round(float(v), 6) for v in b2t(hd)]
    hdr = dict(
        version=1, made=time.strftime('%Y-%m-%d %H:%M'), source='turntable/build/webhair (groom.py on the unrefined '
        'kylemodel.blend head; kylemodel/tools/webhair/export_web_strands.py)',
        frame='glTF model frame of kylemodel.glb: Y up, metres; Blender (x, y, z) -> (x, z, -y)',
        strands=int(len(sel)), points_per_strand=npw, points=int(len(sel) * npw), groom_strands=int(N),
        layout=[dict(name='pos', type='uint16', per='point', comps=3), dict(name='ao', type='uint8', per='point', comps=1),
                dict(name='wneck', type='uint8', per='point', comps=1), dict(name='tone', type='uint8', per='strand', comps=1),
                dict(name='width', type='uint8', per='strand', comps=1)],
        bbox=[[float(v) for v in blo], [float(v) for v in bhi]], quant_err_m=float(err),
        ao='sqrt(visibility) x 255; cosine hemisphere around the hair normal (radial from head_centre, perpendicular '
           'to the strand); full-groom density + opaque head/hood/tee',
        tone_range=[0.4, 1.7], width_scale=32, radius_m=[float(v) for v in G.RADIUS], radius_pow=1.5,
        head_centre=[float(v) for v in b2t(hc)], phone_prefix=PHONE_PREFIX,
        bones_rest=bones, priority=dict(rule='any point y<-0.035 and z<1.76 (Blender)', factor=PRIORITY),
        lengths_cm=[round(float(v) * 100, 1) for v in np.percentile(Ls, [5, 50, 95])],
        bytes=len(blob),
        volume=dict(file='strands_vol.bin', dims=[int(v) for v in vn], lo=[float(v) for v in vlo], voxel=VOL_VOXEL,
                    format='RG8, x fastest: R = log1p(sigma/s0)/log1p(smax/s0) x 255 (extinction 1/m of the full groom), '
                           'G = 255 inside the head / near the hood and tee', sigma0=VOL_SIGMA0, sigma_max=VOL_SIGMA_MAX,
                    bytes=int(vol.nbytes)))
    (out / 'strands.json').write_text(json.dumps(hdr, indent=1))
    log(f'wrote {out}/strands.bin ({len(blob) / 1e6:.2f} MB) + strands.json; quantisation error {err * 1e6:.1f} um; '
        f'bbox {np.round(blo, 3).tolist()} .. {np.round(bhi, 3).tolist()}; bones {bones}')

    # CPU coverage check through the photo camera (no occlusion): full groom vs export vs phone prefix
    gate.mkdir(parents=True, exist_ok=True)
    dq = q / 65535 * (bhi - blo) + blo
    Pb = np.stack([dq[..., 0], -dq[..., 2], dq[..., 1]], -1)            # back to Blender
    cf = splat(P)
    ce = splat(Pb)
    cp = splat(Pb[:PHONE_PREFIX])
    for nm, c in (('splat-full', cf), ('splat-export', ce), ('splat-phone', cp)):
        np.save(gate / f'{nm}.npy', c.astype(np.float32))
    iou = lambda x, y: float(((x > 0) & (y > 0)).sum() / max(((x > 0) | (y > 0)).sum(), 1))
    log(f'splat IoU export vs full {iou(ce, cf):.4f}, phone vs full {iou(cp, cf):.4f}; px full {int(cf.sum())}, '
        f'export {int(ce.sum())}, phone {int(cp.sum())}')
    log(f'done ({time.time() - t0:.1f} s)')


if __name__ == '__main__':
    main()
