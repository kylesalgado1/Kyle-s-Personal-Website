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
        cool = np.array([1.02, 1.04, 1.28]) if o is road else np.array([0.78, 0.77, 0.84])  # photo's road is purple-grey; weathered curb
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
    col[gut, :3] = np.clip(ground.macro_tint('concrete', x[gut], y[gut])[:, :3] * np.array([0.60, 0.58, 0.62]), 0, 1)   # dusty, low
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
        mixed[field] *= np.array([1.45, 1.08, 0.86])
        # the lot is matted, bleached straw over pale soil: the brightest ground in the photo
        mixed[lot] = np.minimum(mixed[lot] * np.array([1.24, 1.05, 0.98]), 1.0)
        # between the hillside lots: shaded olive yards and lawn, not bare tan dirt
        hood = (~lot) & (r > 150) & (r < 1300) & (co[:, 2] < P.hood_limit_height(x) + 8) & (y < P.hood_edge_y(x) + 40)
        mixed[hood] *= np.array([0.70, 0.76, 0.58])
        rgba = np.concatenate([mixed, np.ones((n, 1))], 1).astype(np.float32)
        ca.data.foreach_set('color', rgba.ravel())


def build_streets(street_list, mats, cols):
    meshes = []
    for i, st in enumerate(street_list):
        xs = np.arange(st.x_min, st.x_max + 1e-6, 3.0 if st.y0 < 320 else 6.0)
        hw = st.width / 2
        meshes.append(ribbon(f'Street {i}', xs, st.y, [-hw - 0.6, -hw, -hw / 2, 0, hw / 2, hw, hw + 0.6],
                             T.height, 0.12, mats['asphalt'], mats['_tile_asphalt'], skirt=0.8))
        for side in (-1, 1):
            off = [side * (hw + 0.6), side * (hw + 0.75), side * (hw + 2.3), side * (hw + 2.6)]
            if side < 0:
                off = off[::-1]
            meshes.append(ribbon(f'Sidewalk {i}{side}', xs, st.y, off, T.height, 0.27, mats['concrete'],
                                 mats['_tile_concrete'], skirt=0.9))
    return join_meshes('Neighbourhood streets', meshes, cols['Roads and streets'])


def build_houses(house_list, cols):
    import houses
    cache = {}
    objs = []
    for i, h in enumerate(house_list):
        key = h.asset
        if key not in cache:
            cache[key] = houses.make_house(key[0], key[1], key[2], driveway=(key[2] == 'near'))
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
    # chain-link along the field edge beyond the road (right side, as in the photo)
    seg = 12.0
    fence = houses.make_prop('chainlink_fence', seed=2, length=seg)
    x = -60.0
    while x < 220:
        y0 = 140.0 + 3.0 * math.sin(x / 40.0)
        y1 = 140.0 + 3.0 * math.sin((x + seg) / 40.0)
        rot = math.atan2(y1 - y0, seg)
        # fence meshes start at their origin and run along local +X
        o = instance(f'Chain-link fence {int(x)}', fence, cols['Street props'], x, y0,
                     float(T.height(x, y0)), rot)
        objs.append(o)
        x += seg
    return objs


def build_wood_fences(house_list, cols):
    """Back-yard fences behind near/mid houses (good-neighbour boards)."""
    import houses
    cache = {}
    n = 0
    for h in house_list:
        if h.asset[2] == 'far' or math.hypot(h.x, h.y) > 180:
            continue
        c, s = math.cos(h.rot), math.sin(h.rot)
        L_ = round(h.extra.get('lot_w', 24.0))
        if L_ not in cache:
            cache[L_] = houses.make_prop('wood_fence', seed=3, length=float(L_))
        lx, ly = -L_ / 2.0, 16.5  # back lot line (fence starts at its origin, runs +X)
        x = h.x + lx * c - ly * s; y = h.y + lx * s + ly * c
        instance(f'Wood fence {n}', cache[L_], cols['Street props'], x, y, float(T.height(x, y)), h.rot)
        n += 1
    return n


def build_vegetation(tree_places, cols, quick=False):
    import trees
    lib = trees.build_library(lods=('near', 'mid', 'far'))
    species_variants = {}
    for (sp, var, lod) in lib:
        species_variants.setdefault(sp, set()).add(var)
    rng = np.random.default_rng(5)
    inst = []
    for i, p in enumerate(tree_places):
        sp, _, lod = p.asset
        if sp not in species_variants:
            continue
        if trees.SPECIES[sp]['kind'] == 'shrub':   # shrubs are small on screen sooner
            d = math.hypot(p.x, p.y)
            lod = 'near' if d < 14 else 'mid' if d < 110 else 'far'
        var = int(rng.choice(sorted(species_variants[sp])))
        me = lib.get((sp, var, lod)) or lib.get((sp, var, 'far'))
        o = instance(f'{sp} {i:04d} ({lod})', me, cols['Tree instances'], p.x, p.y, p.z, p.rot, p.scale, p.tint)
        o['lod'] = lod
        o['category'] = 'shrub' if trees.SPECIES[sp]['kind'] == 'shrub' else 'tree'
        inst.append(o)
    log(f'vegetation: {len(inst)} instances')
    return inst


def build_cover(cols, quick=False):
    import ground
    lib = ground.build_cover_library()
    places = P.ground_cover(ground.COVER_KINDS)
    inst = []
    for i, p in enumerate(places):
        me = lib.get(p.asset)
        if me is None:
            continue
        tint = p.tint
        if p.asset[0] in ('dead_weed_stalks', 'thistle'):        # weathered tan-brown, not bleached white
            tint = (tint[0] * 0.84, tint[1] * 0.72, tint[2] * 0.62)
        if p.y > T.road_center_y(p.x) + T.ROAD_HALF_WIDTH:       # field beyond the road
            tint = (min(1.0, tint[0] * 1.40), min(1.0, tint[1] * 1.02), tint[2] * 0.84)
        o = instance(f'{p.asset[0]} {i:04d}', me, cols['Cover instances'], p.x, p.y, p.z, p.rot, p.scale, tint)
        o['category'] = 'grass'
        inst.append(o)
    log(f'ground cover: {len(inst)} instances')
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

    tree_places = (P.yard_trees(house_places) + P.grove_trees(street_list)
                   + P.hill_trees(L.hill_oaks()) + P.foreground_shrubs())
    # the first row's yard trees are the largest trees on screen: full detail for them
    for p in tree_places:
        d = math.hypot(p.x, p.y)
        if p.asset[2] != 'near' and d < 200 and abs(math.atan2(p.x, p.y)) < math.radians(28):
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
        dome['environment_intensity'] = float(LIGHT_STRENGTH)
        dome['environment_gain'] = list(LIGHT_GAIN)
        dome['earth_shadow'] = [list(EARTH_SHADOW[0]), list(EARTH_SHADOW[1])]
        dome['zenith_gain'] = list(ZENITH_GAIN)
        dome['ground_srgb'] = list(WEB_GROUND_SRGB)   # web IBL lower hemisphere (lit straw ground)
    if not args.no_save:
        bpy.ops.file.pack_all()
        bpy.context.preferences.filepaths.save_version = 0   # no .blend1 backup copies
        bpy.ops.wm.save_as_mainfile(filepath=args.out, compress=True)
        log(f'saved {args.out}')


if __name__ == '__main__':
    main()
