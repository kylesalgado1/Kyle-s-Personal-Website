"""Render the textured head (+ eyes if eyes.py has build()) under the subject light.

$BLENDER -b --factory-startup --python tools/preview_head_tex.py -- <out_dir> [samples]
Writes photo-camera render (transparent), its composite over the photo, and 3/4 + side views.
"""
import math
import sys
from pathlib import Path

import bpy
import numpy as np

SRC = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SRC))
import common as C  # noqa: E402
import head as HD  # noqa: E402

argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
out = Path(argv[0]) if argv else C.PREVIEW_DIR / 'head_tex'
samples = int(argv[1]) if len(argv) > 1 else 48
out.mkdir(parents=True, exist_ok=True)

C.reset_scene()
objs = HD.build()
ob = objs[C.OBJ_HEAD]
skin = C.pbr_material(C.MAT_SKIN, base_color_tex='head_basecolor.png', roughness=0.52, specular_level=0.42,
                      subsurface=0.12, subsurface_radius=(1.0, 0.35, 0.2), subsurface_scale=0.004, uv_map='UVMap')
ob.data.materials[0] = skin
try:
    import eyes as EY
    if hasattr(EY, 'build'):
        EY.build()
        print('[preview] eyes from eyes.py')
    else:
        raise ImportError
except Exception as e:  # stand-ins
    print('[preview] eye stand-ins:', e)
    s = C.spec()
    for side in ('L', 'R'):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=C.EYEBALL_RADIUS, location=tuple(s[f'eye_center_{side}']), segments=48, ring_count=24)
        e = bpy.context.active_object
        e.data.materials.append(C.pbr_material('eye stand-in', base_color=(0.55, 0.45, 0.42), roughness=0.1))
        bpy.ops.object.shade_smooth()

C.setup_subject_world()
C.cycles_settings(samples=samples, transparent=True)
cam = C.photo_camera()
C.render_to(out / 'front.png', camera=cam)
s = C.spec()
em = s['eye_mid']
tgt = em + np.array([0, 0.05, -0.035])
for name, (yaw, pitch, dist) in {'q_R': (-30, 2, 0.7), 'q_L': (30, 2, 0.7), 'side_R': (-75, 0, 0.7), 'up': (0, -15, 0.7)}.items():
    yr, pr = math.radians(yaw), math.radians(pitch)
    loc = tgt + dist * np.array([math.sin(yr) * math.cos(pr), -math.cos(yr) * math.cos(pr), math.sin(pr)])
    c2 = C.look_camera('cam_' + name, loc, tgt, lens=85)
    C.render_to(out / f'{name}.png', camera=c2, resolution=(700, 820))
print('[preview] done ->', out)
