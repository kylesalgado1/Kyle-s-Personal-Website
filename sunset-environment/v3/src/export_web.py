"""Export the scene to an optimized GLB for the Three.js site.

    <blender> -b sunset-environment.blend --python src/export_web.py -- [--raw build/x.raw.glb] [--no-optimize]

Runs on the saved .blend and never saves it back. Steps:
  1. Static meshes (houses, props, streets) are merged per material group and
     view sector, so the browser draws a few dozen batches instead of
     thousands of objects. Their transforms are applied.
  2. A soft ambient-occlusion term is baked into the vertex tint of houses,
     terrain and props (Cycles AO bake), because WebGL image-based lighting
     has no occlusion of its own. Blender renders keep using real GI.
  3. glTF export: sky dome (unlit), terrain, road, houses, props, vegetation
     and ground-cover chunks with morph-target wind clips, hero camera.
  4. tools/optimize.mjs: dedup/prune, WebP, quantize, meshopt.
"""
from __future__ import annotations

import argparse
import math
import subprocess
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

import bpy  # noqa: E402
import numpy as np  # noqa: E402

import common as C  # noqa: E402

ROOT = C.ROOT
HERO_CAMERA = 'Sunset overlook camera'
# Vegetation AO for the web (calibrated so three.js canopies match Cycles in the hero view)
VEG_AO = {'distance': 2.0, 'strength': 0.72, 'gamma': 1.6, 'bounce': (1.10, 1.06, 0.72)}
SHRUB_AO = {'distance': 0.8, 'strength': 0.35, 'gamma': 1.0, 'bounce': (1.06, 1.03, 0.85)}   # small, open plants
COVER_AO = {'distance': 0.6, 'strength': 0.22, 'gamma': 1.0, 'bounce': None}


def log(msg, t0=[time.time()]):
    print(f'[export {time.time() - t0[0]:6.1f}s] {msg}', flush=True)


def parse_args():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', default=str(ROOT / 'build' / 'sunset-environment.raw.glb'))
    ap.add_argument('--out', default=str(ROOT / 'sunset-environment.glb'))
    ap.add_argument('--no-optimize', action='store_true')
    ap.add_argument('--no-ao', action='store_true')
    return ap.parse_args(argv)


def sector_of(obj, width_deg=30):
    x, y = obj.matrix_world.translation.x, obj.matrix_world.translation.y
    d = math.hypot(x, y)
    band = 'near' if d < 160 else 'mid' if d < 380 else 'far'
    return band, int((math.degrees(math.atan2(x, y)) + 180) // width_deg)


def merge(name, objs, col):
    """Bake world transforms into copies of the meshes and join them."""
    if not objs:
        return None
    copies = []
    for o in objs:
        me = o.data.copy()
        me.transform(o.matrix_world)
        if o.matrix_world.determinant() < 0:
            me.flip_normals()
        c = bpy.data.objects.new(o.name + '.x', me)
        col.objects.link(c)
        copies.append(c)
    with bpy.context.temp_override(active_object=copies[0], selected_editable_objects=copies,
                                   selected_objects=copies):
        bpy.ops.object.join()
    out = copies[0]
    out.name = name; out.data.name = name
    return out


def bake_vertex_ao(objs, samples=48, distance=6.0, strength=0.75, gamma=0.8, bounce=None):
    """Cycles AO bake into a temporary colour attribute, multiplied into 'tint'."""
    if not objs:
        return
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    C.enable_gpu()
    scene.cycles.samples = samples
    scene.world.light_settings.distance = distance
    for o in objs:
        me = o.data
        if 'tint' not in me.color_attributes:
            ca = me.color_attributes.new('tint', 'FLOAT_COLOR', 'CORNER')
            ca.data.foreach_set('color', np.ones(len(ca.data) * 4, np.float32))
        ao = me.color_attributes.get('_ao') or me.color_attributes.new('_ao', 'FLOAT_COLOR', 'CORNER')
        me.color_attributes.active_color = ao
    for o in objs:
        bpy.ops.object.select_all(action='DESELECT')
        o.select_set(True)
        bpy.context.view_layer.objects.active = o
        try:
            bpy.ops.object.bake(type='AO', target='VERTEX_COLORS', margin=0)
        except RuntimeError as e:
            log(f'AO bake failed on {o.name}: {e}')
            continue
        me = o.data
        ao = me.color_attributes['_ao']; tint = me.color_attributes['tint']
        a = np.empty(len(ao.data) * 4, np.float32); ao.data.foreach_get('color', a); a = a.reshape(-1, 4)
        if tint.domain == 'POINT':
            vi = np.empty(len(me.loops), np.int32); me.loops.foreach_get('vertex_index', vi)
            occ = np.ones(len(me.vertices)); cnt = np.zeros(len(me.vertices))
            np.add.at(cnt, vi, 1); acc = np.zeros(len(me.vertices)); np.add.at(acc, vi, a[:, 0])
            occ = acc / np.maximum(cnt, 1)
        else:
            occ = a[:, 0]
        t = np.empty(len(tint.data) * 4, np.float32); tint.data.foreach_get('color', t); t = t.reshape(-1, 4)
        factor = (1 - strength) + strength * np.clip(occ, 0, 1) ** gamma
        factor = np.repeat(factor[:, None], 3, 1)
        if bounce is not None:   # light that does reach occluded leaves is leaf-bounced: warmer
            factor *= 1 + (np.array(bounce)[None] - 1) * (1 - np.clip(occ, 0, 1))[:, None]
        t[:, :3] = np.clip(t[:, :3] * factor, 0, 1)
        tint.data.foreach_set('color', t.ravel())
        me.color_attributes.remove(me.color_attributes['_ao'])
        me.color_attributes.active_color = me.color_attributes['tint']


def main():
    args = parse_args()
    scene = bpy.context.scene
    bpy.context.view_layer.update()
    exp = C.collection('_web_export')
    # 1. merge static meshes
    groups = {}
    for coll_name, label, width in (('Houses', 'Houses', 360), ('Street props', 'Street props', 360)):
        coll = bpy.data.collections.get(coll_name)
        if not coll:
            continue
        for o in coll.all_objects:
            if o.type != 'MESH':
                continue
            band, sec = sector_of(o, width)
            groups.setdefault((label, band, sec), []).append(o)
    merged = []
    for (label, band, sec), objs in sorted(groups.items()):
        m = merge(f'{label} {band}', objs, exp)
        merged.append(m)
        for o in objs:
            o.hide_render = True; o.hide_set(True)
    log(f'merged {sum(len(v) for v in groups.values())} static objects into {len(merged)}')

    # objects to export
    keep = set()
    for coll_name in ('Sky', 'Terrain', 'Roads and streets', 'Vegetation', 'Ground cover', '_web_export'):
        coll = bpy.data.collections.get(coll_name)
        if coll:
            keep.update(o for o in coll.all_objects if o.type == 'MESH' and not o.hide_render)
    cam = bpy.data.objects.get(HERO_CAMERA)

    # 2. AO into vertex tint for static geometry
    if not args.no_ao:
        ao_targets = [o for o in keep if o.name.startswith(('Houses', 'Street props', 'Neighbourhood streets',
                                                            'Road curb', 'Winding'))]
        terrain = [bpy.data.objects.get(n) for n in ('Vacant lot ground', 'Neighbourhood ground')]
        bake_vertex_ao(ao_targets + [t for t in terrain if t], samples=32, distance=1.6, strength=0.45)
        log(f'AO baked into {len(ao_targets) + 2} objects')
        # Vegetation: WebGL image-based light reaches every leaf card, so canopies rendered
        # ~2x brighter than Cycles (measured, hero view). Bake crown self-occlusion (and the
        # shade of neighbouring crowns) into the chunks' tint. Cycles renders are unaffected.
        veg = [o for o in keep if o.users_collection and o.users_collection[0].name in ('Vegetation', 'Ground cover')]
        trees = [o for o in veg if o.name.startswith('Trees')]
        shrubs = [o for o in veg if o.name.startswith('Shrubs')]
        cover = [o for o in veg if o.name.startswith('Ground cover')]
        bake_vertex_ao(trees, samples=32, distance=VEG_AO['distance'], strength=VEG_AO['strength'], gamma=VEG_AO['gamma'], bounce=VEG_AO['bounce'])
        bake_vertex_ao(shrubs, samples=32, distance=SHRUB_AO['distance'], strength=SHRUB_AO['strength'], gamma=SHRUB_AO['gamma'], bounce=SHRUB_AO['bounce'])
        bake_vertex_ao(cover, samples=32, distance=COVER_AO['distance'], strength=COVER_AO['strength'], gamma=COVER_AO['gamma'], bounce=COVER_AO['bounce'])
        log(f'vegetation AO baked into {len(trees)} tree, {len(shrubs)} shrub and {len(cover)} cover chunks')

    # 3. export
    bpy.ops.object.select_all(action='DESELECT')
    for o in keep:
        o.hide_set(False); o.select_set(True)
    if cam:
        cam.select_set(True)
    Path(args.raw).parent.mkdir(parents=True, exist_ok=True)
    scene.frame_set(1)
    bpy.ops.export_scene.gltf(
        filepath=args.raw, export_format='GLB', use_selection=True,
        export_cameras=True, export_lights=False, export_extras=True,
        export_image_format='AUTO', export_texcoords=True, export_normals=True,
        export_vertex_color='MATERIAL', export_all_vertex_colors=False,
        export_tangents=False, export_attributes=False,
        export_morph=True, export_morph_normal=False, export_morph_animation=True,
        export_animations=True, export_animation_mode='ACTIONS', export_force_sampling=True,
        export_anim_slide_to_zero=True,   # clips start at t=0: exact 12 s seamless loops
        export_optimize_animation_size=False, export_frame_range=False,
        export_yup=True, export_apply=False,
    )
    log(f'raw GLB written: {args.raw} ({Path(args.raw).stat().st_size / 1e6:.1f} MB)')

    # 4. optimize
    if not args.no_optimize:
        cmd = ['node', str(ROOT / 'tools' / 'optimize.mjs'), args.raw, args.out]
        log('optimizing: ' + ' '.join(cmd))
        subprocess.run(cmd, cwd=str(ROOT), check=True)


if __name__ == '__main__':
    main()
