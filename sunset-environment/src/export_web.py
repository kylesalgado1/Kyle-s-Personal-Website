"""Export the scene to an optimized GLB for the Three.js site.

    <blender> -b sunset-environment.blend --python src/export_web.py -- [--raw build/x.raw.glb] [--no-optimize]

Runs on the saved .blend and never saves it back. Steps:
  1. Static meshes (houses, props, streets) are merged per material group and
     view sector, so the browser draws a few dozen batches instead of
     thousands of objects. Their transforms are applied.
  2. A soft ambient-occlusion term is baked into the vertex tint of houses,
     terrain and props (Cycles AO bake), because WebGL image-based lighting
     has no occlusion of its own. Blender renders keep using real GI. Houses
     get a second, wider term (HOUSE_SKY_AO), per-corner tints, and their
     buried corners (under window surrounds) re-sampled inside the face.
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
VEG_AO = {'distance': 2.0, 'strength': 0.66, 'gamma': 1.6, 'bounce': (1.10, 1.10, 0.68)}   # v4 crowns: re-fit to Cycles
SHRUB_AO = {'distance': 0.8, 'strength': 0.35, 'gamma': 1.0, 'bounce': (1.06, 1.03, 0.85)}   # small, open plants
COVER_AO = {'distance': 0.6, 'strength': 0.22, 'gamma': 1.0, 'bounce': None}
# Houses: a second, wider occlusion term. The 1.6 m bake sees eaves, corners and recesses but not the yard
# trees, fences and neighbouring houses that shade a wall from the sky in Cycles (GI): first-row walls
# rendered 10-18 sRGB levels brighter in the browser. With this term the first row's walls match Cycles
# within ~2 levels in the hero view (rows 540-660 within 2; walls under crowns stay ~+9, far rows ~-4).
HOUSE_SKY_AO = {'distance': 6.0, 'strength': 0.7, 'gamma': 1.0}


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


def _bake_ao_corners(o):
    """Cycles AO bake of one object (scene AO settings); per-corner occlusion (1 = open) or None."""
    me = o.data
    if '_ao' in me.color_attributes:
        me.color_attributes.remove(me.color_attributes['_ao'])
    ao = me.color_attributes.new('_ao', 'FLOAT_COLOR', 'CORNER')
    me.color_attributes.active_color = ao
    bpy.ops.object.select_all(action='DESELECT')
    o.select_set(True)
    bpy.context.view_layer.objects.active = o
    try:
        bpy.ops.object.bake(type='AO', target='VERTEX_COLORS', margin=0)
        ao = me.color_attributes['_ao']
        a = np.empty(len(ao.data) * 4, np.float32); ao.data.foreach_get('color', a)
        return a.reshape(-1, 4)[:, 0].astype(np.float64)
    except RuntimeError as e:
        log(f'AO bake failed on {o.name}: {e}')
        return None
    finally:
        if '_ao' in me.color_attributes:
            me.color_attributes.remove(me.color_attributes['_ao'])


# Houses: wall faces run under the window casings / stucco surrounds that sit a few cm proud of them,
# so the corners of a wall strip between two windows are buried (enclosed between the surround and the
# reveal): a vertex bake reads them fully occluded, and the strip turned a flat grey band in the browser,
# while Cycles' per-pixel GI shows the open wall. Corners darker than HOUSE_AO_BURIED are re-sampled
# HOUSE_AO_INSET of the way toward their face's centre, HOUSE_AO_LIFT off the surface, with the real
# geometry as the occluder. Honest corner occlusion (inside corners, under eaves) stays above it.
HOUSE_AO_BURIED = 0.15
HOUSE_AO_INSET = 0.5
HOUSE_AO_LIFT = 0.01


def _occ_unburied(o, occ):
    """o's per-corner occlusion with buried corners re-sampled inside their faces (see HOUSE_AO_BURIED)."""
    me = o.data
    buried = occ < HOUSE_AO_BURIED
    if not buried.any():
        return occ
    n = len(me.polygons)
    ls = np.empty(n, np.int32); me.polygons.foreach_get('loop_start', ls)
    lt = np.empty(n, np.int32); me.polygons.foreach_get('loop_total', lt)
    nrm = np.empty(n * 3, np.float32); me.polygons.foreach_get('normal', nrm); nrm = nrm.reshape(-1, 3)
    vi = np.empty(len(me.loops), np.int32); me.loops.foreach_get('vertex_index', vi)
    co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
    mw = np.array(o.matrix_world)
    co = co @ mw[:3, :3].T + mw[:3, 3]
    nrm = nrm @ np.linalg.inv(mw[:3, :3])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
    face_of = np.repeat(np.arange(n), lt)
    sel = np.unique(face_of[buried])                       # faces with a buried corner
    corners = np.concatenate([np.arange(ls[f], ls[f] + lt[f]) for f in sel])
    p = co[vi[corners]]
    ctr = np.zeros((n, 3)); np.add.at(ctr, face_of, co[vi]); ctr /= lt[:, None]
    fc = face_of[corners]
    p = p + (ctr[fc] - p) * HOUSE_AO_INSET + nrm[fc] * HOUSE_AO_LIFT
    pm = bpy.data.meshes.new(o.name + ' ao probe')
    starts = np.concatenate([[0], np.cumsum(lt[sel])[:-1]])
    pm.from_pydata(p.tolist(), [], [list(range(s0, s0 + k)) for s0, k in zip(starts, lt[sel])])
    px = bpy.data.objects.new(o.name + ' ao probe', pm)
    o.users_collection[0].objects.link(px)
    try:
        occ_px = _bake_ao_corners(px)
        if occ_px is None or len(occ_px) != len(corners):
            return occ
        lp = np.empty(len(pm.loops), np.int32); pm.loops.foreach_get('vertex_index', lp)
        if not np.array_equal(lp, np.arange(len(corners))):
            log(f'AO probe corner order differs on {o.name}; kept the full bake')
            return occ
    finally:
        bpy.data.objects.remove(px); bpy.data.meshes.remove(pm)
    out = occ.copy()
    fix = buried[corners]
    out[corners[fix]] = np.maximum(occ[corners[fix]], occ_px[fix])
    log(f'{o.name}: {int(fix.sum())} buried AO corners re-sampled')
    return out


def _tint_to_corners(me):
    """Move a per-vertex 'tint' to the face corners, so each face keeps its own baked occlusion (a wall's
    window-opening vertices are shared with the deeply occluded reveal faces). Nearly free in the GLB:
    houses are flat shaded, so glTF splits their vertices per face anyway."""
    tint = me.color_attributes['tint']
    if tint.domain != 'POINT':
        return
    t = np.empty(len(tint.data) * 4, np.float32); tint.data.foreach_get('color', t)
    vi = np.empty(len(me.loops), np.int32); me.loops.foreach_get('vertex_index', vi)
    dtype = tint.data_type
    me.color_attributes.remove(tint)
    ca = me.color_attributes.new('tint', dtype, 'CORNER')
    ca.data.foreach_set('color', t.reshape(-1, 4)[vi].ravel())
    me.color_attributes.active_color = ca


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
    for o in objs:
        occ = _bake_ao_corners(o)
        if occ is None:
            continue
        if o.name.startswith('Houses'):
            occ = _occ_unburied(o, occ)
            _tint_to_corners(o.data)
        me = o.data
        tint = me.color_attributes['tint']
        if tint.domain == 'POINT':
            vi = np.empty(len(me.loops), np.int32); me.loops.foreach_get('vertex_index', vi)
            cnt = np.zeros(len(me.vertices)); np.add.at(cnt, vi, 1)
            acc = np.zeros(len(me.vertices)); np.add.at(acc, vi, occ)
            occ = acc / np.maximum(cnt, 1)
        t = np.empty(len(tint.data) * 4, np.float32); tint.data.foreach_get('color', t); t = t.reshape(-1, 4)
        factor = (1 - strength) + strength * np.clip(occ, 0, 1) ** gamma
        factor = np.repeat(factor[:, None], 3, 1)
        if bounce is not None:   # light that does reach occluded leaves is leaf-bounced: warmer
            factor *= 1 + (np.array(bounce)[None] - 1) * (1 - np.clip(occ, 0, 1))[:, None]
        t[:, :3] = np.clip(t[:, :3] * factor, 0, 1)
        tint.data.foreach_set('color', t.ravel())
        me.color_attributes.active_color = me.color_attributes['tint']


def cull_back_faces(obj, cam_pos, cos_min=0.03):
    """Delete faces whose front side points away from a fixed camera position."""
    import bmesh
    me = obj.data
    n = len(me.polygons)
    nrm = np.empty(n * 3, np.float32); me.polygons.foreach_get('normal', nrm); nrm = nrm.reshape(-1, 3)
    ctr = np.empty(n * 3, np.float32); me.polygons.foreach_get('center', ctr); ctr = ctr.reshape(-1, 3)
    v = ctr - cam_pos[None]
    v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)
    away = np.einsum('ij,ij->i', nrm, v) > cos_min
    if not away.any():
        return 0
    bm = bmesh.new(); bm.from_mesh(me); bm.faces.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[bm.faces[i] for i in np.where(away)[0]], context='FACES')
    bm.to_mesh(me); bm.free()
    return int(away.sum())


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
        houses = [o for o in ao_targets if o.name.startswith('Houses')]
        bake_vertex_ao(houses, samples=32, distance=HOUSE_SKY_AO['distance'], strength=HOUSE_SKY_AO['strength'],
                       gamma=HOUSE_SKY_AO['gamma'])
        log(f'wide AO baked into {len(houses)} house objects')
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

    # 2b. the web camera only turns, it never moves: house faces turned away from it are never
    # seen (closed, outward-facing shells), so they are dropped from the merged house meshes
    cam_pos = np.array(cam.matrix_world.translation) if cam else np.array([0.0, 0.0, 1.62])
    culled = sum(cull_back_faces(o, cam_pos) for o in keep if o.name.startswith('Houses'))
    log(f'culled {culled} camera-facing-away house faces')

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
