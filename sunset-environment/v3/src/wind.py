"""Wind for vegetation, portable to glTF.

Vegetation is placed as editable instance objects (linked library meshes) and
then merged into chunks. Each chunk gets four shape keys built from the
per-vertex wind attributes (see common.py):

    WindSin / WindCos        sway  D_v * cos(phi), D_v * sin(phi)
    FlutterSin / FlutterCos  leaf flutter, same trick with its own phase

where phi = per-vertex phase + a travelling-gust phase from the plant's world
position. Animating the weights as (g(t) sin wt, g(t) cos wt) gives every
vertex D_v g(t) sin(wt + phi): each plant moves with its own phase, gusts roll
across the scene, and a single shared action drives everything. The shape
keys export as glTF morph targets and the action as one looping "Wind" clip,
so any glTF viewer (three.js AnimationMixer) plays it without custom shaders.
"""
from __future__ import annotations

import math

import bpy
import numpy as np

import common as C

LOOP_SECONDS = 12.0
FPS = 30
KEYS = ('WindSin', 'WindCos', 'FlutterSin', 'FlutterCos')
# category -> (sway cycles per loop, flutter cycles per loop, amplitude scale)
CATEGORY = {
    'tree': (5, 29, 1.0),
    'shrub': (7, 33, 1.0),
    'grass': (11, 37, 1.0),
}
GUST_WAVELENGTH = 70.0  # metres between gust fronts


def wind_dir():
    w = np.array(C.WIND_DIRECTION, dtype=np.float64)
    w[2] = 0
    return w / np.linalg.norm(w)


# ------------------------------------------------------------ mesh caching
_cache: dict[str, dict] = {}


def _mesh_arrays(me: bpy.types.Mesh) -> dict:
    """Pull everything we need out of a library mesh once (numpy)."""
    key = me.name_full
    if key in _cache:
        return _cache[key]
    nv, nl, npoly = len(me.vertices), len(me.loops), len(me.polygons)
    co = np.empty(nv * 3, np.float32); me.vertices.foreach_get('co', co)
    vi = np.empty(nl, np.int32); me.loops.foreach_get('vertex_index', vi)
    ls = np.empty(npoly, np.int32); me.polygons.foreach_get('loop_start', ls)
    lt = np.empty(npoly, np.int32); me.polygons.foreach_get('loop_total', lt)
    mi = np.empty(npoly, np.int32); me.polygons.foreach_get('material_index', mi)
    sm = np.empty(npoly, bool); me.polygons.foreach_get('use_smooth', sm)
    cn = np.empty(nl * 3, np.float32)
    me.corner_normals.foreach_get('vector', cn)
    uv = None
    if me.uv_layers:
        uv = np.empty(nl * 2, np.float32); me.uv_layers[0].data.foreach_get('uv', uv)
        uv = uv.reshape(-1, 2)
    tint = np.ones((nl, 4), np.float32)
    ca = me.color_attributes.get('tint')
    if ca is not None:
        if ca.domain == 'POINT':
            t = np.empty(nv * 4, np.float32); ca.data.foreach_get('color', t)
            tint = t.reshape(-1, 4)[vi]
        elif ca.domain == 'CORNER':
            t = np.empty(nl * 4, np.float32); ca.data.foreach_get('color', t)
            tint = t.reshape(-1, 4)
    attrs = {}
    for name in C.WIND_ATTRS:
        a = me.attributes.get(name)
        if a is not None and a.domain == 'POINT':
            v = np.empty(nv, np.float32); a.data.foreach_get('value', v)
            attrs[name] = v
        else:
            attrs[name] = np.zeros(nv, np.float32)
    data = dict(co=co.reshape(-1, 3), vi=vi, ls=ls, lt=lt, mi=mi, sm=sm, cn=cn.reshape(-1, 3), uv=uv,
                tint=tint, mats=[m.name if m else '' for m in me.materials], **attrs)
    _cache[key] = data
    return data


def clear_cache():
    _cache.clear()


# ------------------------------------------------------------ chunk builder
def build_chunk(name: str, instances, category: str, col=None, wind: bool = True,
                flutter: bool = True) -> bpy.types.Object:
    """Merge instance objects (or (mesh, matrix, tint, seed) tuples) into one mesh.

    instances: iterable of bpy Objects whose data is a library mesh; their
    world matrix, ``obj.color`` (RGB tint) and name hash vary each copy.
    flutter=False keeps only the two sway keys (distant chunks: flutter is
    invisible there and would double the morph data in the GLB).
    """
    sway_n, flutter_n, amp = CATEGORY[category]
    W = wind_dir()
    perp = np.array([-W[1], W[0], 0.0])
    k = 2 * math.pi / GUST_WAVELENGTH
    verts, loops_vi, loop_start, loop_total, mat_idx, smooth = [], [], [], [], [], []
    normals, uvs, tints = [], [], []
    d_sway, d_flut, ph_sway, ph_flut = [], [], [], []
    mat_names: list[str] = []
    v_off = l_off = 0
    for inst in instances:
        if isinstance(inst, bpy.types.Object):
            # matrix_basis is valid immediately (matrix_world only after a depsgraph update)
            me = inst.data
            M = np.array(inst.matrix_basis if inst.parent is None else inst.matrix_world, dtype=np.float64)
            tint_rgb = np.array(inst.color[:3], np.float32); seed = hash(inst.name) & 0xFFFF
        else:
            me, M, tint_rgb, seed = inst; M = np.asarray(M, np.float64); tint_rgb = np.asarray(tint_rgb, np.float32)
        d = _mesh_arrays(me)
        R = M[:3, :3]; t = M[:3, 3]
        scale = np.cbrt(abs(np.linalg.det(R))) or 1.0
        Rn = R / scale
        co = d['co'] @ R.T + t
        verts.append(co)
        loops_vi.append(d['vi'] + v_off)
        loop_start.append(d['ls'] + l_off); loop_total.append(d['lt'])
        remap = []
        for mname in d['mats']:
            if mname not in mat_names:
                mat_names.append(mname)
            remap.append(mat_names.index(mname))
        remap = np.array(remap or [0], np.int32)
        mat_idx.append(remap[np.clip(d['mi'], 0, len(remap) - 1)])
        smooth.append(d['sm'])
        normals.append(d['cn'] @ Rn.T)
        uvs.append(d['uv'] if d['uv'] is not None else np.zeros((len(d['vi']), 2), np.float32))
        tt = d['tint'].copy(); tt[:, :3] *= tint_rgb[None]
        tints.append(tt)
        if wind:
            rng = np.random.default_rng(seed)
            jitter = rng.uniform(0, 2 * math.pi)
            travel = k * float(np.dot(t[:2], W[:2]))
            lean = W + perp * rng.uniform(-0.25, 0.25)
            bend = d['wind_bend'] * scale * amp
            d_sway.append(bend[:, None] * lean[None])
            ph_sway.append(d['wind_phase'] - travel + jitter)
            # flutter: along the mesh's own vertex normal direction (rotated)
            vn = np.zeros((len(co), 3)); np.add.at(vn, d['vi'], normals[-1])
            vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-6)
            d_flut.append(d['flutter_amp'][:, None] * scale * vn)
            ph_flut.append(d['flutter_phase'] - 0.5 * travel + jitter)
        v_off += len(co); l_off += len(d['vi'])
    if not verts:
        return None
    V = np.concatenate(verts).astype(np.float32)
    VI = np.concatenate(loops_vi); LS = np.concatenate(loop_start); LT = np.concatenate(loop_total)
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(V)); me.vertices.foreach_set('co', V.ravel())
    me.loops.add(len(VI)); me.loops.foreach_set('vertex_index', VI)
    me.polygons.add(len(LS)); me.polygons.foreach_set('loop_start', LS); me.polygons.foreach_set('loop_total', LT)
    uvl = me.uv_layers.new(name='UVMap'); uvl.data.foreach_set('uv', np.concatenate(uvs).astype(np.float32).ravel())
    ca = me.color_attributes.new('tint', 'FLOAT_COLOR', 'CORNER')
    ca.data.foreach_set('color', np.concatenate(tints).astype(np.float32).ravel())
    for mname in mat_names:
        me.materials.append(bpy.data.materials.get(mname))
    me.update(calc_edges=True)
    me.polygons.foreach_set('material_index', np.concatenate(mat_idx))
    me.polygons.foreach_set('use_smooth', np.concatenate(smooth))
    N = np.concatenate(normals).astype(np.float64)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-8)
    me.normals_split_custom_set(N.astype(np.float32).tolist())
    obj = bpy.data.objects.new(name, me)
    (col or bpy.context.scene.collection).objects.link(obj)
    obj['wind_category'] = category
    if wind:
        S = np.concatenate(d_sway); PS = np.concatenate(ph_sway)
        F = np.concatenate(d_flut); PF = np.concatenate(ph_flut)
        if np.abs(S).max() > 1e-6 or np.abs(F).max() > 1e-6:
            obj.shape_key_add(name='Basis', from_mix=False)
            deltas = {
                'WindSin': S * np.cos(PS)[:, None], 'WindCos': S * np.sin(PS)[:, None],
                'FlutterSin': F * np.cos(PF)[:, None], 'FlutterCos': F * np.sin(PF)[:, None],
            }
            for kname in (KEYS if flutter else KEYS[:2]):
                kb = obj.shape_key_add(name=kname, from_mix=False)
                kb.slider_min = -1.0; kb.slider_max = 1.0
                kb.data.foreach_set('co', (V + deltas[kname].astype(np.float32)).ravel())
            assign_wind_action(obj, category)
    return obj


# ------------------------------------------------------------ animation
def gust(t):
    """Slow gust envelope, periodic over the loop (0.55 .. 1.0)."""
    p = 2 * math.pi * t / LOOP_SECONDS
    return 0.78 + 0.15 * math.sin(p + 0.4) + 0.07 * math.sin(3 * p + 1.9)


def flutter_env(t):
    p = 2 * math.pi * t / LOOP_SECONDS
    return 0.7 + 0.3 * math.sin(2 * p + 0.8) * math.sin(p + 0.2)


def wind_action(category: str) -> bpy.types.Action:
    """One shared action per category; creates it on first use."""
    name = f'Wind {category}'
    act = bpy.data.actions.get(name)
    if act is not None:
        return act
    sway_n, flutter_n, _ = CATEGORY[category]
    # temporary Key to author the curves via keyframe_insert, then reuse the action
    tmp_me = bpy.data.meshes.new('_wind_tmp'); tmp_me.vertices.add(1)
    tmp = bpy.data.objects.new('_wind_tmp', tmp_me); bpy.context.scene.collection.objects.link(tmp)
    tmp.shape_key_add(name='Basis')
    kbs = {k: tmp.shape_key_add(name=k) for k in KEYS}
    for kb in kbs.values():
        kb.slider_min = -1.0
    frames = int(LOOP_SECONDS * FPS)
    for f in range(frames + 1):
        t = f / FPS
        ws = 2 * math.pi * sway_n * t / LOOP_SECONDS
        wf = 2 * math.pi * flutter_n * t / LOOP_SECONDS
        g = gust(t); fe = flutter_env(t)
        vals = {'WindSin': g * math.sin(ws), 'WindCos': g * math.cos(ws),
                'FlutterSin': fe * math.sin(wf), 'FlutterCos': fe * math.cos(wf)}
        for kname, kb in kbs.items():
            kb.value = vals[kname]
            kb.keyframe_insert('value', frame=f + 1)
    act = tmp.data.shape_keys.animation_data.action
    act.name = name
    act.use_fake_user = True
    for fc in _fcurves(act):
        for kp in fc.keyframe_points:
            kp.interpolation = 'LINEAR'
    tmp.data.shape_keys.animation_data.action = None
    bpy.data.objects.remove(tmp); bpy.data.meshes.remove(tmp_me)
    return act


def _fcurves(action):
    out = []
    for layer in action.layers:
        for strip in layer.strips:
            for bag in strip.channelbags:
                out.extend(bag.fcurves)
    return out


def assign_wind_action(obj, category):
    act = wind_action(category)
    key = obj.data.shape_keys
    ad = key.animation_data or key.animation_data_create()
    ad.action = act
    if act.slots and ad.action_slot is None:
        ad.action_slot = act.slots[0]


def setup_timeline(scene=None):
    scene = scene or bpy.context.scene
    scene.render.fps = FPS
    scene.frame_start = 1
    scene.frame_end = int(LOOP_SECONDS * FPS)
