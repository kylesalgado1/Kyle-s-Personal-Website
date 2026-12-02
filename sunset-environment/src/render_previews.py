"""Render preview images from the saved scene.

    <blender> -b sunset-environment.blend --python src/render_previews.py -- --outdir DIR [--views hero,match,left,right] [--scale 50] [--samples 64] [--frame 1] [--lens on|off]

--lens off renders without the v4 lens effects (chromatic aberration, veiling glare, vignette,
grain): use it for tools/compare.py calibration, since grain inflates every std reading.

Views:
  hero   the website's authored camera (16:9)
  match  portrait camera framed like the reference photo (for side-by-side)
  left/right/up/down  the look-around extremes the web viewer allows
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

import bpy  # noqa: E402

import common as C  # noqa: E402

HERO = 'Sunset overlook camera'
MATCH = 'Photo match camera'
LOOK_YAW, LOOK_PITCH = 14.0, 4.5   # keep in sync with web/main.js


def main():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument('--outdir', default=str(C.ROOT / 'build' / 'previews'))
    ap.add_argument('--views', default='hero,match')
    ap.add_argument('--scale', type=int, default=50)
    ap.add_argument('--samples', type=int, default=64)
    ap.add_argument('--frame', type=int, default=1)
    ap.add_argument('--engine', default='CYCLES')
    ap.add_argument('--view', default=None, help='override view transform (e.g. Standard)')
    ap.add_argument('--gain', default=None, help='override world light gain r,g,b')
    ap.add_argument('--strength', type=float, default=None)
    ap.add_argument('--soften', type=float, default=None, help='override post.LENS_SOFTEN (implies --lens on)')
    ap.add_argument('--lens', choices=('on', 'off'), default=None,
                    help='rebuild the haze/lens compositor from post.py; off = no lens effects (calibration)')
    a = ap.parse_args(argv)
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene
    scene.render.engine = a.engine
    if a.engine == 'CYCLES':
        C.enable_gpu()
        scene.cycles.samples = a.samples
    vt = scene.view_settings.view_transform
    C.color_management(scene)
    scene.view_settings.view_transform = vt   # keep the scene's own display lock
    if a.view:
        scene.view_settings.view_transform = a.view
    if a.gain or a.strength is not None:
        import build_scene as B
        g = tuple(float(v) for v in a.gain.split(',')) if a.gain else None
        B.apply_light_balance(scene.world, g, a.strength)
    if a.soften is not None:
        import post
        post.LENS_SOFTEN = a.soften
        a.lens = a.lens or 'on'
    if a.lens:
        import post
        post.setup_haze(scene, bpy.data.objects.get('Lavender sunset sky dome'), lens=(a.lens == 'on'))
    scene.frame_set(a.frame)
    hero = bpy.data.objects[HERO]
    base_rot = hero.rotation_euler.copy()
    for view in a.views.split(','):
        cam = hero
        res = (1920, 1080)
        hero.rotation_euler = base_rot
        if view == 'match':
            cam = bpy.data.objects[MATCH]; res = (1086, 1448)
        elif view in ('left', 'right'):
            hero.rotation_euler = (base_rot.x, base_rot.y, base_rot.z + math.radians(LOOK_YAW if view == 'left' else -LOOK_YAW))
        elif view in ('up', 'down'):
            hero.rotation_euler = (base_rot.x + math.radians(LOOK_PITCH if view == 'up' else -LOOK_PITCH), base_rot.y, base_rot.z)
        scene.camera = cam
        scene.render.resolution_x, scene.render.resolution_y = res
        scene.render.resolution_percentage = a.scale
        scene.render.filepath = str(out / f'{view}.png')
        bpy.ops.render.render(write_still=True)
        print('rendered', scene.render.filepath, flush=True)
    hero.rotation_euler = base_rot
    scene.camera = hero


if __name__ == '__main__':
    main()
