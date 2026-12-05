"""Where do the shipped (refined-head) and the webhair (unrefined-head) grooms differ in the photo view?"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tt  # noqa
sys.path.insert(0, str(tt.KM / 'src'))
import common as C  # noqa
L = tt.BUILD / 'webhair' / 'logs'
A = np.load(L / 'measure_existing.npz')['P'].reshape(-1, 20, 3)
B = np.load(L / 'measure_variant.npz')['P'].reshape(-1, 20, 3)
print('shipped', A.shape, 'variant', B.shape)
# match by root (nearest root within 3 mm)
from mathutils.kdtree import KDTree
kd = KDTree(len(A))
for i, p in enumerate(A[:, 0]):
    kd.insert(p, i)
kd.balance()
idx = np.array([kd.find(p)[1] for p in B[:, 0]])
dr = np.linalg.norm(A[idx, 0] - B[:, 0], axis=1)
same = dr < 0.003
print('variant strands with a shipped root within 3 mm:', int(same.sum()), 'of', len(B))
uvA, _ = C.project(A[idx].reshape(-1, 3)); uvB, _ = C.project(B.reshape(-1, 3))
d = np.linalg.norm(uvA - uvB, axis=1).reshape(-1, 20)
d[~same] = np.nan
print('per-point photo-px displacement p50/p90/p99/max:', [round(float(np.nanpercentile(d, q)), 2) for q in (50, 90, 99, 100)])
big = np.nanmax(d, 1) > 3
print('strands moving > 3 px in the photo:', int(np.nansum(big)))
for j in (0, 5, 10, 15, 19):
    print(f'  point {j}: p90 {np.nanpercentile(d[:, j], 90):.2f} px, max {np.nanmax(d[:, j]):.1f}')
Bb = B[big]
print('  their roots: x', np.round(np.percentile(Bb[:, 0, 0], [5, 50, 95]), 3), 'y', np.round(np.percentile(Bb[:, 0, 1], [5, 50, 95]), 3),
      'z', np.round(np.percentile(Bb[:, 0, 2], [5, 50, 95]), 3))
# 3D displacement
d3 = np.linalg.norm(A[idx] - B, axis=2); d3[~same] = np.nan
print('3D displacement mm p50/p90/p99:', [round(float(np.nanpercentile(d3, q)) * 1000, 2) for q in (50, 90, 99)])
