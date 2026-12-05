"""Stage A, step 1a: how well does the shipped turntable groom (grown on the REFINED head) sit on the website's
UNREFINED KM_Head?  Run on the existing scene, read-only (never saved):

  Blender -b turntable/scenes/kyle-turntable.blend --python kylemodel/tools/webhair/measure_existing.py -- OUT.npz

Writes an npz with the per-point distances so later steps can compare.
"""
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tt  # noqa: E402

sys.path.insert(0, str(tt.KM / 'src'))
import common as C  # noqa: E402
import hair as H  # noqa: E402

out = Path(tt.argv()[0]) if tt.argv() else tt.BUILD / 'webhair' / 'logs' / 'measure_existing.npz'


def log(m):
    print(f'[measure] {m}', flush=True)


def mesh_world(obj):
    me = obj.data
    co = np.zeros(len(me.vertices) * 3)
    me.vertices.foreach_get('co', co)
    M = np.asarray(obj.matrix_world)
    return co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]


bpy.context.scene.frame_set(1)
strands = bpy.data.objects['KM_HairStrands']
cu = strands.data
n_pts = len(cu.points)
P = np.zeros(n_pts * 3, np.float32)
cu.points.foreach_get('position', P)
P = P.reshape(-1, 3).astype(float)
NP = 20
N = n_pts // NP
log(f'strands {N}, points {n_pts}; strands matrix_world translation {tuple(np.asarray(strands.matrix_world)[:3, 3])}')
log(f'strands parent {strands.parent.name if strands.parent else None}; mw==I? '
    f'{np.allclose(np.asarray(strands.matrix_world), np.eye(4), atol=1e-6)}')
ref = bpy.data.objects[C.OBJ_HEAD]
log(f'refined head {ref.name} mw==I? {np.allclose(np.asarray(ref.matrix_world), np.eye(4), atol=1e-6)}')

# the shipped, unrefined head, appended again
with bpy.data.libraries.load(str(tt.KM / 'kylemodel.blend'), link=False) as (src, dst):
    dst.objects = [C.OBJ_HEAD]
un = dst.objects[0]
bpy.context.scene.collection.objects.link(un)
bpy.context.view_layer.update()
log(f'unrefined head appended as {un.name}, parent {un.parent.name if un.parent else None}, '
    f'mw==I? {np.allclose(np.asarray(un.matrix_world), np.eye(4), atol=1e-6)}')

Vr, Vu = mesh_world(ref), mesh_world(un)
dv = np.linalg.norm(Vr - Vu, axis=1) if len(Vr) == len(Vu) else None
if dv is not None:
    log(f'head vertex shift refined vs unrefined: moved>0.1mm {int((dv > 1e-4).sum())} of {len(dv)}, '
        f'max {dv.max() * 1000:.1f} mm, p99 {np.percentile(dv, 99) * 1000:.1f} mm')


def signed_dist(obj, pts, maxd=0.03):
    bvh = H._bvh_world(obj)
    d = np.full(len(pts), np.nan)
    find = bvh.find_nearest
    for i, p in enumerate(pts):
        loc, nrm, _, dd = find(p, maxd)
        if loc is None:
            continue
        v = Vector(p) - loc
        d[i] = -dd if v.dot(nrm) < 0.0 else dd
    return d


t = time.time()
d_ref = signed_dist(ref, P)
d_un = signed_dist(un, P)
log(f'distances ({time.time() - t:.1f} s)')
j = np.tile(np.arange(NP), N)
for nm, d in (('refined', d_ref), ('UNREFINED', d_un)):
    ins = d < 0
    log(f'{nm} head: points inside {int(ins.sum())} ({ins.mean() * 100:.2f} %), strands with a point inside '
        f'{int(ins.reshape(N, NP).any(1).sum())}, roots inside {int(ins[j == 0].sum())}, '
        f'inside deeper than 1 mm {int((d < -0.001).sum())}, 3 mm {int((d < -0.003).sum())}, '
        f'5 mm {int((d < -0.005).sum())}, 10 mm {int((d < -0.010).sum())}')
k = H.ctx()
x0 = k.x0
dx = np.abs(P[:, 0] - x0)
temple = (P[:, 2] > 1.60) & (P[:, 2] < 1.73) & (P[:, 1] < 0.005) & (dx > 0.045)
both = temple & np.isfinite(d_ref) & np.isfinite(d_un)
log(f'temple/cheek zone (z 1.60-1.73, y<0.005, |dx|>45mm): {int(temple.sum())} points, {int(both.sum())} within 30 mm '
    f'of both heads')
for q in (1, 5, 25, 50, 75, 95):
    log(f'  p{q}: d_ref {np.nanpercentile(d_ref[both], q) * 1000:6.1f} mm  d_un {np.nanpercentile(d_un[both], q) * 1000:6.1f} mm'
        f'  d_un-d_ref {np.nanpercentile((d_un - d_ref)[both], q) * 1000:6.1f} mm')
# hover: points that lie on the refined head (< 3 mm) but more than 5 mm off the unrefined one
hover = both & (d_ref < 0.003) & (d_un > 0.005)
sink = np.isfinite(d_un) & (d_un < -0.001)
log(f'hover (on refined <3mm, >5mm off unrefined): {int(hover.sum())}; sunk >1mm into unrefined: {int(sink.sum())}')
if sink.any():
    S = P[sink]
    log(f'  sunk points: x {S[:, 0].min():.3f}..{S[:, 0].max():.3f}, y {S[:, 1].min():.3f}..{S[:, 1].max():.3f}, '
        f'z {S[:, 2].min():.3f}..{S[:, 2].max():.3f}; by side: x<x0 {int((S[:, 0] < x0).sum())}, x>x0 {int((S[:, 0] >= x0).sum())}')
    for zb in np.arange(1.50, 1.82, 0.02):
        m = (S[:, 2] >= zb) & (S[:, 2] < zb + 0.02)
        if m.any():
            log(f'    z {zb:.2f}-{zb + 0.02:.2f}: {int(m.sum())} pts, front(y<0) {int((S[m, 1] < 0).sum())}, '
                f'depth p50 {np.median(d_un[sink][m]) * 1000:.1f} mm, max {d_un[sink][m].min() * 1000:.1f} mm')
np.savez_compressed(out, P=P.astype(np.float32), d_ref=d_ref.astype(np.float32), d_un=d_un.astype(np.float32),
                    Vr=Vr.astype(np.float32), Vu=Vu.astype(np.float32))
log(f'wrote {out}')
