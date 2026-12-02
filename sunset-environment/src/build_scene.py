"""Build the photoreal lavender-sunset neighbourhood environment from scratch.

    <blender> -b --factory-startup --python src/build_scene.py -- [--out path.blend] [--quick]

Produces sunset-environment.blend (all textures packed). Everything is
procedural and seeded, so the same command always rebuilds the same scene.
Pieces:
    sky.py      photographic dusk sky dome + world lighting
    terrain.py  height field (lot, road bed, neighbourhood slope, hills)
    layout.py   terrain meshes, road, painted far-hill texture
    placement.py streets, houses, trees, shrubs, ground cover positions
    houses.py   procedural California houses + street props
    trees.py    procedural trees/shrubs with LODs and wind attributes
    ground.py   ground materials and scatterable ground cover
    wind.py     per-plant phase-shifted wind as shape keys / glTF morphs
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Matrix  # noqa: E402
from mathutils.kdtree import KDTree  # noqa: E402

import common as C  # noqa: E402
import layout as L  # noqa: E402
import placement as P  # noqa: E402
import terrain as T  # noqa: E402
import wind as W  # noqa: E402

HERO_CAMERA = 'Sunset overlook camera'
# Sky light as the camera saw it: the photo's white balance made the land far less
# magenta than the visible sky. These per-channel gains (linear) and strength
# scale the world lighting only, not the visible dome. Calibrated against the
# photo with tools/compare.py; the web viewer applies the same numbers.
LIGHT_GAIN = (1.20, 2.14, 1.30)
LIGHT_STRENGTH = 1.0
VIEW_TRANSFORM = 'Standard'
MATCH_CAMERA = 'Photo match camera'


def parse_args():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(C.ROOT / 'sunset-environment.blend'))
    ap.add_argument('--quick', action='store_true', help='fewer instances, for fast iteration')
    ap.add_argument('--no-save', action='store_true')
    return ap.parse_args(argv)


def log(msg, t0=[time.time()]):
    print(f'[build {time.time() - t0[0]:7.1f}s] {msg}', flush=True)


# ------------------------------------------------------------------ helpers
def collections():
    root = bpy.context.scene.collection
    names = ['Sky', 'Terrain', 'Roads and streets', 'Houses', 'Street props', 'Vegetation',
             'Ground cover', 'Cameras', 'Editable instances']
    cols = {n: C.collection(n, root) for n in names}
    cols['Tree instances'] = C.collection('Tree instances', cols['Editable instances'])
    cols['Cover instances'] = C.collection('Cover instances', cols['Editable instances'])
    return cols


def image_mean_linear(img_name):
    """Mean linear albedo of a texture (for matching tints to the macro colour)."""
    arr = C.read_image(C.tex_path(img_name))[..., :3]
    return C.srgb_to_linear(arr.reshape(-1, 3).mean(0))


def material_image(mat, kind='Base Color'):
    for node in mat.node_tree.nodes:
        if node.type == 'TEX_IMAGE' and node.image and node.image.colorspace_settings.name == 'sRGB':
            return node.image
    return None


def instance(name, me, col, x, y, z, rot=0.0, scale=1.0, tint=(1, 1, 1)):
    obj = bpy.data.objects.new(name, me)
    col.objects.link(obj)
    obj.location = (x, y, z)
    obj.rotation_euler = (0.0, 0.0, rot)
    obj.scale = (scale, scale, scale)
    obj.color = (*tint, 1.0)
    return obj


def ribbon(name, xs, ycurve, offsets, zfunc, lift, mat, tile, skirt=0.0):
    """A strip along x following y(x), with cross-section offsets (metres)."""
    xs = np.asarray(xs, dtype=np.float64)
    yc = ycurve(xs)
    dy = np.gradient(yc, xs)
    t = np.stack([np.ones_like(xs), dy], -1); t /= np.linalg.norm(t, axis=1, keepdims=True)
    n = np.stack([-t[:, 1], t[:, 0]], -1)
    offs = np.asarray(offsets, dtype=np.float64)
    pts = np.stack([xs, yc], -1)[:, None, :] + n[:, None, :] * offs[None, :, None]
    z = zfunc(pts[..., 0], pts[..., 1]) + lift
    if skirt:
        z[:, 0] -= skirt; z[:, -1] -= skirt
    verts = np.concatenate([pts, z[..., None]], -1).reshape(-1, 3)
    nx, na = len(xs), len(offs)
    s = np.r_[0, np.cumsum(np.hypot(np.diff(xs), np.diff(yc)))]
    faces, uvs = [], []
    for i in range(nx - 1):
        for j in range(na - 1):
            faces.append((i * na + j, (i + 1) * na + j, (i + 1) * na + j + 1, i * na + j + 1))
            for (ii, jj) in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)):
                uvs.append((s[ii] / tile, offs[jj] / tile))
    me = C.mesh_from_arrays(name, verts, faces, uvs=np.array(uvs), materials=[mat], smooth=True)
    ca = me.color_attributes.new('tint', 'FLOAT_COLOR', 'POINT')
    ca.data.foreach_set('color', np.ones(len(verts) * 4, np.float32))
    return me


def join_meshes(name, mesh_list, col):
    """Join several mesh datablocks (already in world space) into one object."""
    objs = []
    for me in mesh_list:
        o = bpy.data.objects.new(me.name, me); col.objects.link(o); objs.append(o)
    if not objs:
        return None
    with bpy.context.temp_override(active_object=objs[0], selected_editable_objects=objs, selected_objects=objs):
        bpy.ops.object.join()
    objs[0].name = name; objs[0].data.name = name
    return objs[0]


# -------------------------------------------------------------- scene parts
def build_sky(cols):
    import sky
    if not hasattr(sky, 'build_sky'):   # sky module unavailable: approximate dusk world
        log('WARNING: sky.build_sky missing, using the preview dusk world')
        C.setup_preview_world()
        return None
    sky.generate_textures()
    dome = sky.build_sky(collection=cols['Sky'])
    apply_light_balance(bpy.context.scene.world)
    import sky_detail   # v4: high-resolution sky over the band the web camera can see
    sky_detail.build_inset(cols['Sky'])
    return dome


# Lighting-only sky behind the viewer: the visible dome mirrors the photographed
# sunset side, but the real sky opposite the afterglow is the Earth's shadow (cool,
# dim) under the pink Belt of Venus. web/main.js applies the same function.
EARTH_SHADOW = ((0.26, 0.29, 0.54), (0.45, 0.42, 0.60))   # el < 5 deg, el 8..18 deg (linear gains)
# Upper sky gain (all azimuths, el > ~25 deg). The phone photo's ground reads about
# twice as bright as the sunset band alone would light it; the open sky overhead is
# what lights horizontal ground, so the lighting copy of the sky is lifted there.
ZENITH_GAIN = (2.15, 1.93, 1.40)
MID_TREE_DIST = 450.0    # trees nearer than this use the mid LOD (far LOD beyond)
XFAR_TREE_DIST = 1250.0  # v4: hillside trees beyond this use the 'xfar' LOD (~60 tris)
WEB_GROUND_SRGB = (0.30, 0.23, 0.18)   # web/main.js PMREM ground disc (Cycles sees the real ground)
HILL_SPECULAR = 0.0      # 'Specular IOR Level' of the far hills (0.5 = default)


def earth_shadow_gain(az, el):
    """Per-direction linear gain (N, 3); az/el in radians, az 0 = view direction."""
    c0, c1 = np.array(EARTH_SHADOW[0]), np.array(EARTH_SHADOW[1])
    eld = np.degrees(el)[:, None]
    f = c0 + (c1 - c0) * T.smoothstep(5, 8, eld)
    f = f + (1.0 - f) * T.smoothstep(18, 45, eld)
    w = T.smoothstep(80, 150, np.degrees(np.abs(az)))[:, None]
    g = 1.0 + (f - 1.0) * w
    z = 1.0 + (np.array(ZENITH_GAIN) - 1.0) * T.smoothstep(25, 60, eld)
    return g * z


def make_light_equirect(src='sky_equirect.png', dst='sky_light_equirect.png'):
    img = C.read_image(C.tex_path(src))[..., :3]
    h, w, _ = img.shape
    v = 1.0 - (np.arange(h) + 0.5) / h
    u = (np.arange(w) + 0.5) / w
    U, V = np.meshgrid(u, v)
    az = (U - 0.25) * 2 * math.pi
    az = (az + math.pi) % (2 * math.pi) - math.pi
    el = (V - 0.5) * math.pi
    g = earth_shadow_gain(az.ravel(), el.ravel()).reshape(h, w, 3)
    lin = C.srgb_to_linear(img) * g
    C.save_image(dst, C.linear_to_srgb(lin))
    return dst


def apply_light_balance(world, gain=None, strength=None):
    """Insert a colour gain between the sky image and the world Background."""
    gain = gain or LIGHT_GAIN
    strength = LIGHT_STRENGTH if strength is None else strength
    nt = world.node_tree
    env = next((n for n in nt.nodes if n.type == 'TEX_ENVIRONMENT'), None)
    if env is not None and env.image and 'sky_light_equirect' not in env.image.name:
        env.image = C.load_image(make_light_equirect(), 'sRGB')
    bg = next(n for n in nt.nodes if n.type == 'BACKGROUND')
    bal = nt.nodes.get('Light balance')
    if bal is None:
        src = bg.inputs['Color'].links[0].from_socket if bg.inputs['Color'].links else None
        bal = nt.nodes.new('ShaderNodeMix'); bal.name = bal.label = 'Light balance'
        bal.data_type = 'RGBA'; bal.blend_type = 'MULTIPLY'
        bal.location = (bg.location.x - 220, bg.location.y)
        bal.inputs['Factor'].default_value = 1.0
        if src is not None:
            nt.links.new(src, bal.inputs[6])
        nt.links.new(bal.outputs[2], bg.inputs['Color'])
    bal.inputs[7].default_value = (*gain, 1.0)
    bg.inputs['Strength'].default_value = strength


def build_ground(cols):
    import ground
    gm = ground.build_ground_materials()
    L.paint_macro_texture(force=True)  # depends on the terrain shape
    hills = C.pbr_material('Hills far', base_color_tex='hills_macro.png', roughness=0.95)
    # no grazing-angle sky sheen on the far grass (it flattened the gully scrub to +-10 levels)
    C.set_specular_level(hills, HILL_SPECULAR)
    for n in hills.node_tree.nodes:
        if n.type == 'TEX_IMAGE':
            n.extension = 'EXTEND'
    grass_img = material_image(gm['dry_grass'])
    mats = dict(gm)
    mats['hills'] = hills
    for k in ('dirt', 'dry_grass', 'asphalt', 'concrete'):
        mats['_tile_' + k] = ground.TILE_M[k]
    mats['_mean_dry_grass'] = image_mean_linear(Path(grass_img.filepath).name) if grass_img else np.array([0.25, 0.19, 0.12])
    terrain_objs = L.build_terrain_meshes(mats, cols['Terrain'])
    ground_tints(terrain_objs, ground)
    road, curb = L.build_road(mats, cols['Roads and streets'])
    for o in (road, curb):
        key = 'asphalt' if o is road else 'concrete'
        cool = np.array([1.02, 1.04, 1.28]) if o is road else np.array([0.62, 0.61, 0.68])  # photo's road is purple-grey; v4: dirtier curb
        _paint_tint(o.data, lambda x, y, k=key, c=cool: np.clip(ground.macro_tint(k, x, y)[:, :3] * c, 0, 1))
    _road_detail_tints(road, ground)
    return mats, terrain_objs


def _road_detail_tints(road, ground):
    """Per-corner tints for the road's painted markings (worn white) and gutter pan (concrete)."""
    me = road.data
    ca = me.color_attributes['tint']
    if ca.domain != 'CORNER':
        return
    n = len(me.loops)
    col = np.empty(n * 4, np.float32); ca.data.foreach_get('color', col); col = col.reshape(-1, 4)
    vi = np.empty(n, np.int32); me.loops.foreach_get('vertex_index', vi)
    co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
    mi = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get('material_index', mi)
    ls = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get('loop_start', ls)
    lt = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get('loop_total', lt)
    loop_mat = np.repeat(mi, lt)
    x, y = co[vi, 0].astype(np.float64), co[vi, 1].astype(np.float64)
    paint = loop_mat == L.ROAD_MAT_PAINT
    wear = 0.80 + 0.20 * np.clip(T.fbm(x / 0.6, y / 0.6, 3, seed=61) * 0.5 + 0.5, 0, 1)
    col[paint, :3] = (wear[paint, None] * np.array([0.97, 0.96, 1.0]))
    gut = loop_mat == L.ROAD_MAT_GUTTER
    # v4: the photo shows no pale gutter strip on the near edge: dusty, nearly asphalt-dark
    col[gut, :3] = np.clip(ground.macro_tint('concrete', x[gut], y[gut])[:, :3] * np.array([0.40, 0.38, 0.42]), 0, 1)
    ca.data.foreach_set('color', col.ravel())


def _paint_tint(me, fn):
    n = len(me.vertices)
    co = np.empty(n * 3, np.float32); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
    ca = me.color_attributes.get('tint') or me.color_attributes.new('tint', 'FLOAT_COLOR', 'POINT')
    rgb = fn(co[:, 0].astype(np.float64), co[:, 1].astype(np.float64))
    if ca.domain == 'POINT':
        rgba = np.concatenate([rgb, np.ones((n, 1))], 1).astype(np.float32)
    else:
        vi = np.empty(len(me.loops), np.int32); me.loops.foreach_get('vertex_index', vi)
        rgba = np.concatenate([rgb[vi], np.ones((len(vi), 1))], 1).astype(np.float32)
    ca.data.foreach_set('color', rgba.ravel())


GROUND_BANK_LIFT = 0.20   # v5 polish: ground tint gain on the bank's face (placement.bank_face)


def ground_tints(terrain_objs, ground):
    """Near ground uses the ground module's mottled tints (lot dirt, dry grass);
    they blend into the landscape-derived tint by ~400 m so far and near agree."""
    for obj in terrain_objs.values():
        me = obj.data
        ca = me.color_attributes['tint']
        n = len(me.vertices)
        co = np.empty(n * 3, np.float32); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
        old = np.empty(n * 4, np.float32); ca.data.foreach_get('color', old); old = old.reshape(-1, 4)[:, :3]
        x, y = co[:, 0].astype(np.float64), co[:, 1].astype(np.float64)
        r = np.hypot(x, y)
        lot = y < T.road_center_y(x) - T.ROAD_HALF_WIDTH + 1.0
        near = np.where(lot[:, None], ground.macro_tint('dirt', x, y)[:, :3], ground.macro_tint('dry_grass', x, y)[:, :3])
        w = T.smoothstep(400.0, 150.0, r)[:, None]                     # 1 near, 0 far
        w = np.where(lot[:, None], 1.0, w)
        mixed = near * w + old * (1 - w)
        # the photo's dry field beyond the road is a saturated golden straw
        field = (~lot) & (r < 160)
        mixed[field] *= np.array([1.58, 1.10, 0.84])   # v4: +red (v3 field was 12 levels short)
        # v5: the ground under the field's cover follows its patches: bare soil is a duller, darker
        # brown than the straw-tinted ground, and the floor of the tall stands is in shade
        fb = field & (y > P.field_far_edge(x))
        fb &= P.in_field(x, y)              # only under the field's cover (not the first row's yards)
        if fb.any():
            hab = P.field_habitat(x[fb], y[fb])
            soil = hab['bare'][:, None] * (np.array([0.74, 0.76, 0.84]) - 1.0) + 1.0
            shade = 1.0 - 0.16 * hab['tall'][:, None]
            mixed[fb] *= soil * shade * np.array([1.0, 1.09, 1.14])   # less orange straw ground (R is at 1)
            # v5 polish: the bank's face is a paler, brighter straw than its toe and crest (photo L81 vs
            # render 71), and the left strip a paler one (as the straw on it: placement.STRIP_PALE)
            mixed[fb] *= 1.0 + GROUND_BANK_LIFT * hab['bank'][:, None]
            mixed[fb] *= 1.0 + (np.array(P.STRIP_PALE) - 1.0) * hab['strip'][:, None]
        # v5: the web stores vertex colours in 8 bits: clamp here too, so Cycles shows what the web shows
        mixed[field] = np.minimum(mixed[field], 1.0)
        # the lot is matted, bleached straw over pale soil: the brightest ground in the photo
        mixed[lot] = np.minimum(mixed[lot] * np.array([1.24, 1.05, 0.98]), 1.0)
        # between the hillside lots: shaded olive yards and lawn, not bare tan dirt
        hood = (~lot) & (r > 150) & (r < 1300) & (co[:, 2] < P.hood_limit_height(x) + 8) & (y < P.hood_edge_y(x) + 40)
        mixed[hood] *= np.array([0.70, 0.76, 0.58])
        # v5: the yards of the first rows (now in view over the hollow) are patchy: green and dead
        # lawn, mulch, paving; not one flat olive floor
        yd = hood & (r < 330)
        if yd.any():
            m = T.fbm(x[yd] / 13.0, y[yd] / 9.0, 3, seed=401)
            k = T.smoothstep(-0.3, 0.3, m)[:, None]
            j = 1.0 + 0.10 * T.fbm(x[yd] / 4.0, y[yd] / 3.0, 2, seed=402)[:, None]
            f = (np.array([0.84, 0.95, 0.78]) * (1 - k) + np.array([1.16, 1.08, 1.04]) * k) * j
            w_ = T.smoothstep(330.0, 280.0, r[yd])[:, None]
            mixed[yd] *= f * w_ + (1 - w_)
        rgba = np.concatenate([mixed, np.ones((n, 1))], 1).astype(np.float32)
        ca.data.foreach_set('color', rgba.ravel())


def _runs(mask):
    """Index ranges [i0, i1) of the True runs in a boolean array."""
    m = np.r_[False, mask, False].astype(np.int8)
    d = np.diff(m)
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def build_streets(street_list, mats, cols):
    meshes = []
    for i, st in enumerate(street_list):
        xs_all = np.arange(st.x_min, st.x_max + 1e-6, 3.0 if st.y0 < 320 else 6.0)
        hw = st.width / 2
        hill = st.y0 > 1100
        # v4 hillside streets: only where houses stand (below the subdivision's upper limit, and not
        # across slopes too steep to build on, where a lone road would read as a pale scar)
        if hill:
            ys_all = st.y(xs_all)
            ok = ((T.height(xs_all, ys_all) < P.hood_limit_height(xs_all) + 2)
                  & (L._sample(L._house_density(), xs_all, ys_all) > 0.5))
        else:
            ok = np.ones(len(xs_all), bool)
        for (i0, i1) in _runs(ok):
            if i1 - i0 < 4:
                continue
            xs = xs_all[i0:i1]
            meshes.append(ribbon(f'Street {i}.{i0}', xs, st.y, [-hw - 0.6, -hw, -hw / 2, 0, hw / 2, hw, hw + 0.6],
                                 T.height, 0.12, mats['asphalt'], mats['_tile_asphalt'], skirt=0.8))
            if not hill:
                meshes += _sidewalks(i, xs, st, hw, mats)
    return join_meshes('Neighbourhood streets', meshes, cols['Roads and streets'])


def _sidewalks(i, xs, st, hw, mats):
    meshes = []
    for side in (-1, 1):
        off = [side * (hw + 0.6), side * (hw + 0.75), side * (hw + 2.3), side * (hw + 2.6)]
        if side < 0:
            off = off[::-1]
        meshes.append(ribbon(f'Sidewalk {i}{side}', xs, st.y, off, T.height, 0.27, mats['concrete'],
                             mats['_tile_concrete'], skirt=0.9))
    return meshes


def build_houses(house_list, cols):
    import houses
    cache = {}
    objs = []
    for i, h in enumerate(house_list):
        # v5: no driveway slab on a lot that falls away across the footprint (it stood out as a
        # wall); first-row houses carry their own paint (houses.make_house(first_row=...))
        drive = h.asset[2] == 'near' and h.extra.get('fall', 0.0) <= 1.0
        fr, hero = h.extra.get('first_row'), bool(h.extra.get('hero'))
        dark = bool(h.extra.get('dark_roof'))     # v6: the photo's dark roofs over the bank (placement)
        key = (*h.asset, drive, fr, hero, dark)
        if key not in cache:
            cache[key] = houses.make_house(key[0], key[1], key[2], driveway=drive, first_row=fr, hero=hero,
                                           dark_roof=dark)
            _scale_tint(cache[key], HOUSE_TINT_SCALE)
        me = cache[key]
        o = instance(f'House {i:03d} | {key[0]} | {key[2]}', me, cols['Houses'], h.x, h.y, h.z, h.rot)
        objs.append(o)
    log(f'houses: {len(objs)} placed, {len(cache)} unique meshes')
    return objs


HOUSE_TINT_SCALE = 0.84   # walls facing the viewer read darker in the photo (calibrated)


def _scale_tint(me, k):
    ca = me.color_attributes.get('tint')
    if ca is None:
        return
    a = np.empty(len(ca.data) * 4, np.float32); ca.data.foreach_get('color', a); a = a.reshape(-1, 4)
    a[:, :3] *= k
    ca.data.foreach_set('color', a.ravel())


def build_props(cols):
    import houses
    objs = []
    light = houses.make_prop('streetlight', seed=1, height=7.4)   # photo's pole: ~7.5 m
    for i, x in enumerate([8.0, -62.0, 72.0, 135.0, -128.0]):   # the first is the photo's pole (right edge)
        y = float(T.road_center_y(x)) + T.ROAD_HALF_WIDTH + 1.1
        # arm toward +X, as on the photo's pole at the right edge
        o = instance(f'Street light {i}', light, cols['Street props'], x, y, float(T.height(x, y)) + 0.1,
                     rot=0.0)
        objs.append(o)
    # v5: no chain-link along y ~140 any more: the first row's downhill lots back onto the bank
    # there, behind their own back fence (build_first_row_fence)
    return objs


def build_wood_fences(house_list, cols):
    """Back-yard fences behind near/mid houses (good-neighbour boards). v5: street 0's downhill lots
    back onto the bank beyond the road; they share one continuous back fence (the photo's fence line
    over the bank crest) with side fences between the lots."""
    import houses
    cache = {}
    n = 0
    first = [h for h in house_list if h.extra.get('street') == 0 and h.extra.get('side') == -1]
    for h in house_list:
        if h.asset[2] == 'far' or math.hypot(h.x, h.y) > 180 or h in first:
            continue
        r0 = h.extra.get('rot0', h.rot)     # v5: the street-facing frame (the hero house turns its back)
        c, s = math.cos(r0), math.sin(r0)
        L_ = round(h.extra.get('lot_w', 24.0))
        if L_ not in cache:
            cache[L_] = houses.make_prop('wood_fence', seed=3, length=float(L_))
        lx, ly = -L_ / 2.0, 16.5  # back lot line (fence starts at its origin, runs +X)
        x = h.x + lx * c - ly * s; y = h.y + lx * s + ly * c
        instance(f'Wood fence {n}', cache[L_], cols['Street props'], x, y, float(T.height(x, y)), r0)
        n += 1
    return n + build_first_row_fence(first, cols)


FIRST_ROW_PANEL = 2.44      # one fence panel (8 ft); v6: panels stay level and step down a slope
FENCE_JOG = 0.35            # v6: neighbours' back fences don't line up exactly (the field stops 1 m short)
FENCE_SHADE = (0.84, 1.10)  # v6: lot-to-lot weathering of the boards (multiplier on the lot's tone)
FENCE_SHADE_STEP = 0.12     # v6: neighbouring lots differ at least this much in weathering
FENCE_HEIGHT_STEP = (0.0, 0.0, 0.15, -0.12, 0.25)   # v6: lot-to-lot height change on top of the v5 draw (m)


def build_first_row_fence(first, cols):
    """One continuous back fence along street 0's downhill lots (P.first_row_fence_runs), lot by lot
    in different boards (mostly sun-greyed, as in the photo) and heights. Its runs face the camera:
    the light boards-only mesh (-Y faces). Side fences between neighbouring lots and returns at the
    ends of each run: the full two-sided mesh. v6: each lot's fence is one mesh along its chord, its
    panels level and stepping down the slope (v5 pitched 4.88 m segments: on the fall into the hollow
    they read as one grey wedge), with its own jog, shade, style and height (v5: one straight band)."""
    import houses
    if not first:
        return 0
    st = P.streets()[0]
    rng = np.random.default_rng(83)
    var = np.random.default_rng(84)    # v6 lot variation: own stream (the v5 tone / height draws keep their values)
    side = houses.make_prop('wood_fence', seed=9, length=11.0, weathered=True)
    n = 0
    for ri, (x0, x1, lots) in enumerate(P.first_row_fence_runs()):
        cuts = [x0] + [0.5 * (a + b) for a, b in zip(lots[:-1], lots[1:])] + [x1]   # lot lines
        ends, prev = [], None
        for i in range(len(cuts) - 1):
            tone = int(rng.choice(len(houses.FENCE_TONES), p=houses.FENCE_TONE_P))
            hgt = float(rng.choice([1.83, 1.83, 1.98, 1.75]))
            xm = 0.5 * (cuts[i] + cuts[i + 1])
            jog = float(var.uniform(-FENCE_JOG, FENCE_JOG))
            shade = float(var.uniform(*FENCE_SHADE))
            style = str(var.choice(houses.FENCE_STYLES))
            dh = float(var.choice(FENCE_HEIGHT_STEP))
            if 0.0 < math.atan2(xm, float(P.first_row_back_y(xm, st))) < 0.25:
                # the photo's fence line over the bank (right of the view centre): grey, plain boards,
                # no brighter than the tone (the photo is ~40 at match rows 840-880)
                tone, shade, style, dh = 0, min(shade, 1.0), 'plain', 0.0
            elif prev and prev[0] == tone:  # neighbouring lots in the same boards differ in style and weathering
                if prev[1] == style:
                    style = next(sy for sy in houses.FENCE_STYLES if sy != style)
                if abs(shade - prev[2]) < FENCE_SHADE_STEP:
                    shade = prev[2] + (FENCE_SHADE_STEP if prev[2] < 0.97 else -FENCE_SHADE_STEP)
            prev = (tone, style, shade)
            k = max(1, int(round((cuts[i + 1] - cuts[i]) / FIRST_ROW_PANEL)))
            xs = np.linspace(cuts[i], cuts[i + 1], k + 1)
            ys = P.first_row_back_y(xs, st) + jog
            zg = T.height(xs, ys)
            bot = np.minimum(zg[:-1], zg[1:]) - 0.04              # level panels: bottoms step with the ground
            L_ = math.hypot(xs[-1] - xs[0], ys[-1] - ys[0])
            me = houses.make_prop('wood_fence', seed=7 + 10 * tone + 100 * ri + i, length=L_, height=hgt + dh,
                                  tone=tone, lite=True, steps=[float(b - bot[0]) for b in bot], shade=shade,
                                  style=style)
            instance(f'First-row back fence {n}', me, cols['Street props'], float(xs[0]), float(ys[0]), float(bot[0]),
                     math.atan2(ys[-1] - ys[0], xs[-1] - xs[0]))
            ends.append((float(ys[0]), float(ys[-1])))
            n += 1
        # side fences between neighbouring lots (from the more camera-side of the two jogs) and returns
        # closing the yards at both ends of the run, all running from the back fence toward the street
        for j, xm in enumerate(cuts):
            ya = min(ends[j - 1][1] if j > 0 else 1e9, ends[j][0] if j < len(ends) else 1e9)
            tx = st.tangent(xm)
            ang = math.atan2(tx[1], tx[0]) + math.pi / 2
            instance(f'First-row side fence {n}', side, cols['Street props'], float(xm), ya, float(T.height(xm, ya)), ang)
            n += 1
    return n


def build_vegetation(tree_places, cols, quick=False):
    import trees
    lib = trees.build_library(lods=('near', 'mid', 'far', 'xfar'))
    species_variants = {}
    for (sp, var, lod) in lib:
        species_variants.setdefault(sp, set()).add(var)
    rng = np.random.default_rng(5)
    inst = []
    z_at = _terrain_probe()
    for i, p in enumerate(tree_places):
        sp, _, lod = p.asset
        if sp not in species_variants:
            continue
        if p.extra.get('field'):      # v5 polish: field scrub sits on the terrain mesh (see SEAT_SINK)
            rr = 0.6 * trees.SPECIES[sp]['crown_radius'] * p.scale
            p.z = min(z_at(p.x + dx, p.y + dy) for dx, dy in ((0, 0), (rr, 0), (-rr, 0), (0, rr), (0, -rr))) - 0.05
        if trees.SPECIES[sp]['kind'] == 'shrub':   # shrubs are small on screen sooner
            d = math.hypot(p.x, p.y)
            lod = 'near' if d < 14 else 'mid' if d < 110 else 'far'
        if lod == 'far' and math.hypot(p.x, p.y) > XFAR_TREE_DIST:
            lod = 'xfar'
        var = int(rng.choice(sorted(species_variants[sp])))
        me = lib.get((sp, var, lod)) or lib.get((sp, var, 'far'))
        if p.extra.get('lift') and trees.SPECIES[sp]['kind'] == 'tree':   # v5 polish: keep v4's crown top
            p.scale = max(0.5 * p.scale, p.scale - (p.extra['lift'] + KEEP_TOP_MARGIN) / float(me.get('height', 10.0)))
        o = instance(f'{sp} {i:04d} ({lod})', me, cols['Tree instances'], p.x, p.y, p.z, p.rot, p.scale, p.tint)
        o['lod'] = lod
        o['category'] = 'shrub' if trees.SPECIES[sp]['kind'] == 'shrub' else 'tree'
        if 'bark_tint' in p.extra:   # foliage family tint in obj.color; bark keeps its own
            o['bark_tint'] = [float(v) for v in p.extra['bark_tint']]
        inst.append(o)
    log(f'vegetation: {len(inst)} instances')
    return inst


KEEP_TOP_MARGIN = 0.2   # metres: a yard tree on lifted ground ends this far below v4's crown top (placement.LIFT_KEEP_TOP_AZ)


# v5 polish: the hollow left of the view centre shows the back fences of street 0's uphill lots and
# street 1's downhill lots (the greenbelt between them: placement.hollow_trees). They follow the
# ground segment by segment: a straight run set at one end's ground height (build_wood_fences) is
# buried at the other end on these 10 % slopes, which left the yards a blank plane.
HOLLOW_FENCE_AZ = (-0.66, 0.02)   # azimuth window (rad) of the hollow (as placement.HOLLOW_GREEN_AZ)
HOLLOW_FENCE_SEG = 4.88           # two 2.44 m panels per segment
HOLLOW_FENCE_INSET = 0.35         # metres inside the back lot line (clear of build_wood_fences' run)
# seed, height, sun-greyed, shade, style. The shade keeps the greenbelt run (behind street 0's second
# row, seen in look-left) from reading as one long pale band, the same fault as the first-row fence.
HOLLOW_FENCE_KINDS = ((21, 1.83, False, 0.92, 'plain'), (22, 1.83, False, 0.80, 'shadowbox'),
                      (23, 1.98, True, 0.84, 'old'), (24, 1.75, True, 0.96, 'plain'))


def build_hollow_fences(house_list, street_list, cols):
    import houses
    rng = np.random.default_rng(87)
    cache = {}
    n = 0
    # street 1's downhill lots: lot lines halfway between neighbours (no overlapping, z-fighting runs)
    s1 = sorted(h.x for h in house_list if h.extra.get('street') == 1 and h.extra.get('side') == -1)
    cut = {x: (0.5 * (a + x) if a is not None and x - a < 40.0 else None,
               0.5 * (x + b) if b is not None and b - x < 40.0 else None)
           for a, x, b in zip([None] + s1[:-1], s1, s1[1:] + [None])}
    for h in house_list:
        street, side = h.extra.get('street'), h.extra.get('side')
        if not ((street == 0 and side == 1) or (street == 1 and side == -1)) or h.extra.get('fill'):
            continue
        kind = HOLLOW_FENCE_KINDS[int(rng.integers(len(HOLLOW_FENCE_KINDS)))]
        if not HOLLOW_FENCE_AZ[0] < math.atan2(h.x, h.y) < HOLLOW_FENCE_AZ[1]:
            continue
        L_ = float(h.extra.get('lot_w', 24.0))
        k = max(1, int(round(L_ / HOLLOW_FENCE_SEG)))
        if street == 1:                 # street 1's lots (no fence of their own beyond 180 m): the street's frame
            st = street_list[1]
            lo, hi = cut[h.x]
            x0 = h.x - L_ / 2 if lo is None else max(lo, h.x - L_ / 2)
            x1 = h.x + L_ / 2 if hi is None else min(hi, h.x + L_ / 2)
            xs = np.linspace(x0, x1, max(1, int(round((x1 - x0) / HOLLOW_FENCE_SEG))) + 1)
            pts = [(float(xx), float(st.y(xx)) - P.HOLLOW_BACK + HOLLOW_FENCE_INSET) for xx in xs]
        else:                           # street 0's: parallel to build_wood_fences' run, just inside it
            r0 = h.extra.get('rot0', h.rot)
            c, s_ = math.cos(r0), math.sin(r0)
            if c < 0.8:                 # corner lots turned side-on: their back is a side yard
                continue
            ly = 16.5 - HOLLOW_FENCE_INSET
            pts = [(h.x + lx * c - ly * s_, h.y + lx * s_ + ly * c) for lx in np.linspace(-L_ / 2, L_ / 2, k + 1)]
        if kind not in cache:
            cache[kind] = houses.make_prop('wood_fence', seed=kind[0], length=HOLLOW_FENCE_SEG, height=kind[1],
                                           weathered=kind[2], shade=kind[3], style=kind[4], lite=True)
        pts.sort()                        # left to right: the boards (-Y faces) look at the camera
        for (xa, ya), (xb, yb) in zip(pts[:-1], pts[1:]):
            za, zb = float(T.height(xa, ya)), float(T.height(xb, yb))
            seg = math.hypot(xb - xa, yb - ya)
            o = instance(f'Hollow back fence {n}', cache[kind], cols['Street props'], xa, ya, za - 0.04)
            o.rotation_euler = (0.0, -math.atan2(zb - za, seg), math.atan2(yb - ya, xb - xa))
            o.scale = (seg / HOLLOW_FENCE_SEG, 1.0, 1.0)
            n += 1
    return n


# v5: field cover colour (instance tint multipliers by kind, on top of the patch tone). The photo's
# bank is ~12 levels brighter in every channel than v4's (R a little more): v4's red gain was
# clamped away at 1.0 on the instance, while the card meshes themselves only carry 0.45-0.8, so the
# web's 8-bit limit applies to the product (mesh tint x instance tint), capped per mesh below.
FIELD_COVER_GAIN = {
    'grass_patch': (1.80, 1.63, 1.60),     # v5 polish: +4 % (v5 merge: 1.73, 1.56, 1.53)
    'grass_short': (1.85, 1.69, 1.67),     # v5 polish: +5 % (v5 merge: 1.76, 1.60, 1.58)
    'dead_weed_stalks': (0.74, 0.58, 0.47),     # dead mustard / fennel: dark weathered brown
    'thistle': (0.74, 0.58, 0.47),
}


def _mesh_tint_max(me):
    ca = me.color_attributes.get('tint')
    if ca is None:
        return np.ones(3)
    a = np.empty(len(ca.data) * 4, np.float32); ca.data.foreach_get('color', a)
    return np.maximum(a.reshape(-1, 4)[:, :3].max(0), 1e-3)


# v5 polish: field cover is seated on the terrain MESH, not on terrain.height: on the lip and the bank
# the mesh's rings are ~3 m apart and its chords run up to 0.2 m below the analytic surface, so
# clumps hovered over it and, under the low front sky, each hovering card showed a crisp near-black
# strip of its own shadow beneath it (the field's dark streaks). The clump's footprint follows the
# mesh's slope and sinks into it.
SEAT_SINK = 0.02              # metres: every sampled card base ends at least this far into the mesh
SEAT_SPAN = (0.75, 0.40)      # half-width across / half-depth along the view of a clump's card bases (m, x scale)
TERRAIN_GROUND = ('Vacant lot ground', 'Neighbourhood ground')


def _terrain_probe():
    """z(x, y) of the rendered terrain mesh (highest hit straight down)."""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    trees_ = []
    for name in TERRAIN_GROUND:
        o = bpy.data.objects.get(name)
        if o is not None:            # the triangles the renderer and the glTF export use
            me = o.data
            verts = [o.matrix_world @ v.co for v in me.vertices]
            trees_.append(BVHTree.FromPolygons(verts, [tuple(t.vertices) for t in me.loop_triangles]))

    def z_at(x, y):
        hits = [t.ray_cast(Vector((x, y, 500.0)), Vector((0.0, 0.0, -1.0)))[0] for t in trees_]
        hits = [h.z for h in hits if h is not None]
        return max(hits) if hits else float(T.height(x, y))
    return z_at


def _seat_field(o, z_at, scale):
    """Seat a field cover instance on the terrain mesh: tilt its footprint to the mesh's local slope
    (in the instance frame) and sink it so that no sampled card base hovers."""
    x, y, rot = o.location.x, o.location.y, o.rotation_euler.z
    c, s_ = math.cos(rot), math.sin(rot)
    hx, hy = SEAT_SPAN[0] * scale, SEAT_SPAN[1] * scale
    pts = ((0.0, 0.0), (hx, 0.0), (-hx, 0.0), (0.0, hy), (0.0, -hy))
    zs = [z_at(x + lx * c - ly * s_, y + lx * s_ + ly * c) for lx, ly in pts]
    gx, gy = (zs[1] - zs[2]) / (2 * hx), (zs[3] - zs[4]) / (2 * hy)
    o.location.z = min(z - gx * lx - gy * ly for z, (lx, ly) in zip(zs, pts)) - SEAT_SINK
    o.rotation_euler = (math.atan(gy), -math.atan(gx), rot)    # XYZ: Rz(rot) Ry Rx, tilts in the instance frame


def build_cover(cols, quick=False):
    import ground
    lib = ground.build_cover_library()
    # the lot's scatter is unchanged (same kinds, same random stream); its beyond-the-road part is
    # replaced by the v5 field layer (indices kept: the instance name seeds the wind phase)
    old_kinds = {k: v for k, v in ground.COVER_KINDS.items() if not v.get('field_layer')}
    places = P.ground_cover(old_kinds)
    inst = []
    for i, p in enumerate(places):
        me = lib.get(p.asset)
        if me is None:
            continue
        if p.y > T.road_center_y(p.x) + T.ROAD_HALF_WIDTH:       # field beyond the road: v5 layer below
            continue
        tint = p.tint
        if p.asset[0] in ('dead_weed_stalks', 'thistle'):        # weathered tan-brown, not bleached white
            tint = (tint[0] * 0.84, tint[1] * 0.72, tint[2] * 0.62)
        o = instance(f'{p.asset[0]} {i:04d}', me, cols['Cover instances'], p.x, p.y, p.z, p.rot, p.scale, tint)
        o['category'] = 'grass'
        inst.append(o)
    n_lot = len(inst)
    caps = {}
    z_at = _terrain_probe()
    field = P.field_cover(ground.COVER_KINDS)
    for j, p in enumerate(field):
        me = lib.get(p.asset)
        if me is None:
            continue
        if p.asset not in caps:
            caps[p.asset] = 0.995 / _mesh_tint_max(me)
        t = np.asarray(p.tint) * np.asarray(FIELD_COVER_GAIN.get(p.asset[0], (1.0, 1.0, 1.0)))
        t = t * min(1.0, float(np.min(caps[p.asset] / np.maximum(t, 1e-6))))   # hue-preserving 8-bit cap
        t = t * p.extra.get('shade', 1.0)            # the crest's darker straw (after the cap: it always shows)
        o = instance(f'{p.asset[0]} {len(places) + j:04d}', me, cols['Cover instances'], p.x, p.y, p.z, p.rot,
                     p.scale, tuple(float(c) for c in t))
        _seat_field(o, z_at, p.scale)
        o['category'] = 'grass'
        inst.append(o)
    kinds = {}
    for p in field:
        kinds[p.asset[0]] = kinds.get(p.asset[0], 0) + 1
    log(f'ground cover: {len(inst)} instances ({n_lot} lot/road, field {kinds})')
    return inst


def chunk_vegetation(tree_inst, cover_inst, cols):
    """Merge instances into wind chunks by category, distance band and sector."""
    groups = {}
    for o in tree_inst + cover_inst:
        x, y = o.location.x, o.location.y
        d = math.hypot(x, y)
        cat = o.get('category', 'tree')
        if cat == 'grass':
            band = 'near' if d < 12 else 'mid'
        else:
            band = 'near' if d < 70 else 'mid' if d < 200 else 'far'
        sector = int((math.degrees(math.atan2(x, y)) + 180) // 40)
        groups.setdefault((cat, band, sector if band != 'near' else 0), []).append(o)
    chunks = []
    for (cat, band, sector), objs in sorted(groups.items()):
        windy = band != 'far'
        label = {'tree': 'Trees', 'shrub': 'Shrubs', 'grass': 'Ground cover'}[cat]
        name = f'{label} {band} {sector:02d}'
        col = cols['Ground cover'] if cat == 'grass' else cols['Vegetation']
        ch = W.build_chunk(name, objs, cat, col, wind=windy, flutter=(band == 'near'))
        if ch is not None:
            chunks.append(ch)
    log(f'chunks: {len(chunks)} ({sum(C.triangle_count(c) for c in chunks)} tris)')
    return chunks


YARD_TINTS = [  # multipliers on the dry-grass texture: suburban yard surfaces
    (0.62, 0.80, 0.50),   # irrigated lawn
    (0.75, 0.85, 0.58),   # tired lawn
    (0.95, 0.92, 0.80),   # dead lawn
    (0.55, 0.45, 0.40),   # bark mulch beds
    (1.05, 1.00, 0.92),   # gravel / decomposed granite
]


def contact_darkening(terrain_objs, tree_places, house_places):
    """Terrain tint: soft occlusion under canopies/around houses, and yard surfaces."""
    import trees as TR

    def _small(p):   # shrubs and saplings: Cycles shades their contact; only a faint skirt here
        sp = p.asset[0]
        return TR.SPECIES.get(sp, {}).get('kind') == 'shrub' or sp == 'scrub_sapling'
    pts = ([(p.x, p.y, (1.4 if _small(p) else 4.5) * p.scale, 2 if _small(p) else 0) for p in tree_places]
           + [(h.x, h.y, 11.0, 1) for h in house_places])
    kd = KDTree(len(pts))
    for i, (x, y, r, _) in enumerate(pts):
        kd.insert((x, y, 0.0), i)
    kd.balance()
    hk = KDTree(len(house_places))
    for i, h in enumerate(house_places):
        hk.insert((h.x, h.y, 0.0), i)
    hk.balance()
    rng = np.random.default_rng(9)
    yard = [YARD_TINTS[int(rng.choice(len(YARD_TINTS), p=[0.25, 0.25, 0.25, 0.15, 0.10]))] for _ in house_places]
    for obj in terrain_objs.values():
        me = obj.data
        ca = me.color_attributes.get('tint')
        n = len(me.vertices)
        co = np.empty(n * 3, np.float32); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
        col = np.empty(n * 4, np.float32); ca.data.foreach_get('color', col); col = col.reshape(-1, 4)
        for i in range(n):
            x, y = co[i, 0], co[i, 1]
            if x * x + y * y > 900 ** 2:
                continue
            occ = 1.0
            for (_, idx, dist) in kd.find_range((x, y, 0.0), 14.0):
                r = pts[idx][2]
                occ *= 1.0 - (0.42, 0.25, 0.18)[pts[idx][3]] * math.exp(-(dist / r) ** 2)
            hit = hk.find((x, y, 0.0))
            if hit[1] is not None and hit[2] < 15.0:
                w = 1.0 - max(0.0, (hit[2] - 9.0) / 6.0)
                yt = yard[hit[1]]
                col[i, :3] *= [(1 - w) + w * c for c in yt]
            col[i, :3] *= occ
        ca.data.foreach_set('color', col.ravel())


def build_cameras(cols):
    scene = bpy.context.scene
    cams = {}
    # hero: the website view. match: the photo's lens (f = 2611 px on 1448 px -> 65 mm)
    # and its horizon (row 760 -> pitch +0.8 deg), for side-by-side comparison.
    for name, loc, pitch_deg, lens in [(HERO_CAMERA, (0.0, 0.0, 1.62), 2.5, 42.0),
                                       (MATCH_CAMERA, (0.0, 0.0, 1.62), 0.8, 65.0)]:
        cd = bpy.data.cameras.new(name)
        cd.lens = lens; cd.sensor_width = 36.0; cd.clip_start = 0.3; cd.clip_end = 15000.0
        o = bpy.data.objects.new(name, cd); cols['Cameras'].objects.link(o)
        o.location = loc
        o.rotation_euler = (math.radians(90 + pitch_deg), 0.0, 0.0)
        cams[name] = o
    scene.camera = cams[HERO_CAMERA]
    return cams


def render_settings():
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    C.enable_gpu()
    cy = scene.cycles
    cy.samples = 160
    cy.use_adaptive_sampling = True
    cy.adaptive_threshold = 0.02
    cy.use_denoising = True
    cy.max_bounces = 8
    cy.diffuse_bounces = 4
    cy.glossy_bounces = 3
    cy.transparent_max_bounces = 48
    cy.sample_clamp_indirect = 4.0
    scene.render.resolution_x, scene.render.resolution_y = 1920, 1080
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    scene.render.image_settings.file_format = 'PNG'
    C.color_management(scene)
    # Display lock: plain sRGB ("Standard") <-> three.js NoToneMapping. Dusk values sit
    # in the PBR Neutral toe, which strips green from the darks; Standard keeps them.
    scene.view_settings.view_transform = VIEW_TRANSFORM
    W.setup_timeline(scene)
    scene.frame_set(1)


# ---------------------------------------------------------------------- main
def main():
    args = parse_args()
    C.reset_scene()
    W.clear_cache()
    scene = bpy.context.scene
    scene.unit_settings.system = 'METRIC'
    cols = collections()
    W.setup_timeline(scene)

    build_sky(cols); log('sky')
    mats, terrain_objs = build_ground(cols); log('terrain + road')

    street_list = P.streets()
    import houses as H
    house_places = P.houses(street_list, styles=list(H.STYLES))
    build_streets(street_list, mats, cols); log('streets')
    build_houses(house_places, cols)
    build_props(cols)
    nf = build_wood_fences(house_places, cols); log(f'props + {nf} fences')

    base_houses = [h for h in house_places if not h.extra.get('fill')]
    fill_houses = [h for h in house_places if h.extra.get('fill')]
    # v5: new trees (fill lots, the photo's trees by its tile-roofed house) go last, so every other
    # tree keeps its variant draw
    tree_places = (P.yard_trees(base_houses) + P.grove_trees(street_list)
                   + P.hill_trees(L.hill_oaks()) + P.foreground_shrubs(avoid=house_places)
                   + P.fill_yard_trees(fill_houses) + P.hero_trees(house_places)
                   + P.hollow_trees(street_list))
    nh = build_hollow_fences(house_places, street_list, cols); log(f'hollow back fences: {nh}')
    # the first row's yard trees are the largest trees on screen: full detail for them
    for p in tree_places:
        d = math.hypot(p.x, p.y)
        if p.extra.get('lod_lock'):
            p.asset = (p.asset[0], p.asset[1], p.extra['lod_lock'])
        elif p.asset[2] != 'near' and d < 200 and abs(math.atan2(p.x, p.y)) < math.radians(28):
            p.asset = (p.asset[0], p.asset[1], 'near')
        elif p.asset[2] == 'far' and d < MID_TREE_DIST:
            # the neighbourhood's front rows: leafy mid cards, not far LOD mass cards (faceted)
            p.asset = (p.asset[0], p.asset[1], 'mid')
    tree_inst = build_vegetation(tree_places, cols, args.quick)
    cover_inst = build_cover(cols, args.quick)
    chunk_vegetation(tree_inst, cover_inst, cols)
    # editable instances stay in the file but out of the view layer (and out of renders/exports)
    vl = bpy.context.view_layer
    vl.layer_collection.children['Editable instances'].exclude = True
    contact_darkening(terrain_objs, tree_places, house_places); log('contact darkening')

    build_cameras(cols)
    render_settings()
    import post
    dome = bpy.data.objects.get('Lavender sunset sky dome')
    post.setup_haze(scene, dome)
    if dome is not None:  # read by the web viewer (glTF extras -> userData)
        hp = post.haze_params()
        dome['haze_color_srgb'] = list(hp['color_srgb'])
        dome['haze_near'] = hp['near']
        dome['haze_far'] = hp['far']
        dome['haze_max'] = hp['max']
        dome['haze_scale'] = hp['scale']
        dome['haze_hscale'] = hp['hscale']   # v4: height falloff of the haze layer
        dome['haze_z0'] = hp['z0']
        dome['environment_intensity'] = float(LIGHT_STRENGTH)
        dome['environment_gain'] = list(LIGHT_GAIN)
        dome['earth_shadow'] = [list(EARTH_SHADOW[0]), list(EARTH_SHADOW[1])]
        dome['zenith_gain'] = list(ZENITH_GAIN)
        dome['ground_srgb'] = list(WEB_GROUND_SRGB)   # web IBL lower hemisphere (lit straw ground)
        for k, v in post.lens_params().items():        # v4: web/main.js applies the same lens
            dome['lens_' + k] = float(v)
    if not args.no_save:
        bpy.ops.file.pack_all()
        bpy.context.preferences.filepaths.save_version = 0   # no .blend1 backup copies
        bpy.ops.wm.save_as_mainfile(filepath=args.out, compress=True)
        log(f'saved {args.out}')


if __name__ == '__main__':
    main()
