"""Quick look at the analytic head shape (no fitting, no eye holes): lat-long mesh, Workbench renders.

$BLENDER -b --factory-startup --python tools/head_shape_preview.py -- <out_dir> [res]
"""
import math
import sys
import time
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import common as C  # noqa: E402
import head_shape as HS  # noqa: E402

argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
out = Path(argv[0]) if argv else C.PREVIEW_DIR / 'head_shape'
res = int(argv[1]) if len(argv) > 1 else 220
out.mkdir(parents=True, exist_ok=True)

t0 = time.time()
H = HS.RadialHead()
nu, nv = 2 * res, res
az = np.linspace(-np.pi, np.pi, nu, endpoint=False)
el = np.linspace(-np.pi / 2 + 0.02, np.pi / 2 - 0.02, nv)
A, E = np.meshgrid(az, el)
d = np.stack([np.cos(E) * np.sin(A), np.sin(E), np.cos(E) * np.cos(A)], -1).reshape(-1, 3)
pts, parts = H.points(d)
pts[:, 0] += H.neck_bulge_offset(pts)       # the neck's sideways bulge (a vertex displacement in head.py)
print(f'radial sampling {len(d)} rays: {time.time() - t0:.1f}s')

# canonical (mm, x right, y up, z forward) -> character frame (m)
s = C.spec()
em = s['eye_mid']
P = np.stack([em[0] + pts[:, 0] / 1000, em[1] - pts[:, 2] / 1000, em[2] + pts[:, 1] / 1000], -1)
faces = []
for j in range(nv - 1):
    for i in range(nu):
        a = j * nu + i
        b = j * nu + (i + 1) % nu
        faces.append((a, b, b + nu, a + nu))
C.reset_scene()
me = C.mesh_from_arrays('head_shape', P, faces)
ob = C.object_from_mesh('head_shape', me)
mat = C.pbr_material('clay', base_color=(0.62, 0.42, 0.36), roughness=0.6)
me.materials.append(mat)
for name in ('KM_Eye_L', 'KM_Eye_R'):
    side = 'L' if name.endswith('L') else 'R'
    bpy.ops.mesh.primitive_uv_sphere_add(radius=C.EYEBALL_RADIUS, location=tuple(s[f'eye_center_{side}']), segments=32, ring_count=16)
    e = bpy.context.active_object
    e.data.materials.append(C.pbr_material('eye white', base_color=(0.8, 0.78, 0.76), roughness=0.2))
    bpy.ops.object.shade_smooth()

scene = bpy.context.scene
scene.render.engine = 'BLENDER_WORKBENCH'
scene.display.shading.light = 'STUDIO'
scene.display.shading.color_type = 'MATERIAL'
scene.display.shading.show_cavity = False
scene.render.film_transparent = True
eye = em.copy()
cams = {
    'front': (C.photo_camera(), None),
}
C.render_to(out / 'front.png', camera=cams['front'][0])
views = {'side_R': (-90, 0), 'q_R': (-35, 0), 'q_L': (35, 0), 'below': (0, -25), 'back': (180, 5), 'top': (0, 70)}
for name, (yaw, pitch) in views.items():
    yr, pr = math.radians(yaw), math.radians(pitch)
    dist = 0.75
    tgt = em + np.array([0, 0.06, -0.03])
    loc = tgt + dist * np.array([math.sin(yr) * math.cos(pr), -math.cos(yr) * math.cos(pr), math.sin(pr)])
    cam = C.look_camera('cam_' + name, loc, tgt, lens=85)
    C.render_to(out / f'{name}.png', camera=cam, resolution=(700, 800))
print(f'done {time.time() - t0:.1f}s ->', out)
