"""Placeholder bust for the web viewer, built while the real character is in progress.

A mannequin in the character frame of ``src/common.py`` (metres, Blender Z-up, faces -Y):
ellipsoid head at the photo's eye height with a nose, eyeballs with an iris (so eye
rotation is visible), upper/lower lid shells, a dark hair cap, an elliptic neck through
``C.neck_ellipses()`` and a rounded box torso down to z 0.95. Everything is skinned to the
full deform armature from ``C.skeleton()`` (``KM_Rig``), and ``KM_Head`` carries working
``blink_L`` / ``blink_R`` shape keys (the upper lid of that eye swings down 73 deg about the
eye centre). The rig object (the GLB's root node) and the scene carry the extras the viewer
reads: ``photo_origin_world`` and ``photo_camera``.

    /Volumes/Blender/Blender.app/Contents/MacOS/Blender -b --factory-startup \
        --python tools/make_placeholder.py -- [--out web/placeholder.glb] [--no-render] [--samples 24]
    (npm run placeholder: --no-render)

Outputs: web/placeholder.glb (glTF binary, +Y up, skins, shape keys + morph normals, extras; next to the viewer,
which shows it while ../kylemodel.glb is missing - never in a capture or with an explicit ?model) and, without
--no-render, previews/placeholder/{render_open,render_blink,overlay}.png (Cycles, photo camera, the environment's
sky light; the overlay puts the render over the photo).
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import common as C  # noqa: E402

import bpy  # noqa: E402
import bmesh  # noqa: E402
import numpy as np  # noqa: E402

PREVIEW = C.PREVIEW_DIR / 'placeholder'
LID_CLOSE_DEG = 73.0        # upper-lid swing for a full blink (rim goes from 35 deg above the gaze to 38 below)
LID_R_UPPER = 0.0148        # outer radius of the upper lid shell (> eyeball / cos(36.5 deg): stays outside mid-blink)
LID_R_LOWER = 0.0140


# ----------------------------------------------------------------------------- small geometry helpers
def unit(v):
    v = np.asarray(v, np.float64)
    return v / np.linalg.norm(v)


def rotate(points, center, axis, angle_rad):
    """Rodrigues rotation of (N, 3) points about ``axis`` through ``center``."""
    k = unit(axis)
    p = np.asarray(points, np.float64) - center
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return center + p * c + np.cross(k, p) * s + np.outer(p @ k, k) * (1 - c)


def sphere_rings(center, radii, axis, thetas_deg, n_seg, ref=(0.0, 0.0, 1.0)):
    """Vertices on an ellipsoid-ish sphere in rings at polar angles ``thetas_deg`` from ``axis``.

    ``radii`` is a scalar (sphere) or (3,) world-axis semi-axes applied after building a unit
    sphere around ``axis``. Theta 0/180 make single pole vertices. Returns (verts, faces)."""
    axis = unit(axis)
    ref = np.asarray(ref, np.float64)
    if abs(axis @ unit(ref)) > 0.95:
        ref = np.array([1.0, 0.0, 0.0])
    e1 = unit(np.cross(axis, ref))
    e2 = np.cross(axis, e1)
    verts, starts, poles = [], [], []
    for th in thetas_deg:
        t = math.radians(th)
        starts.append(len(verts))
        if th in (0, 180):
            poles.append(True)
            verts.append(math.cos(t) * axis)
        else:
            poles.append(False)
            for k in range(n_seg):
                a = 2 * math.pi * k / n_seg
                verts.append(math.cos(t) * axis + math.sin(t) * (math.cos(a) * e1 + math.sin(a) * e2))
    faces = []
    for i in range(len(thetas_deg) - 1):
        a0, a1 = starts[i], starts[i + 1]
        for k in range(n_seg):
            k2 = (k + 1) % n_seg
            if poles[i]:
                faces.append((a0, a1 + k, a1 + k2))
            elif poles[i + 1]:
                faces.append((a0 + k, a1, a0 + k2))
            else:
                faces.append((a0 + k, a1 + k, a1 + k2, a0 + k2))
    v = np.array(verts) * np.asarray(radii, np.float64) + np.asarray(center, np.float64)
    return v, faces


def orient_outward(verts, faces, center_of):
    """Flip faces whose normal points toward ``center_of(face_centroid)`` (star-shaped parts)."""
    out = []
    for f in faces:
        p = verts[list(f)]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        if len(f) == 4:
            n = n + np.cross(p[2] - p[0], p[3] - p[0])
        cen = p.mean(0)
        out.append(tuple(f) if n @ (cen - center_of(cen)) >= 0 else tuple(reversed(f)))
    return out


class Part:
    """Accumulates sub-meshes (with per-vertex bone weights) into one object."""

    def __init__(self):
        self.verts, self.faces, self.weights, self.colors, self.tags = [], [], [], [], []
        self.n = 0

    def add(self, verts, faces, weights, color=(1.0, 1.0, 1.0), tag=''):
        verts = np.asarray(verts, np.float64)
        off = self.n
        self.verts.append(verts)
        self.faces += [tuple(i + off for i in f) for f in faces]
        if callable(weights):
            weights = [weights(p) for p in verts]
        elif isinstance(weights, dict):
            weights = [weights] * len(verts)
        self.weights += list(weights)
        cols = np.asarray(color, np.float64)
        self.colors.append(np.broadcast_to(cols, (len(verts), 3)) if cols.ndim == 1 else cols)
        self.tags += [tag] * len(verts)
        self.n += len(verts)
        return np.arange(off, self.n)

    def build(self, name, materials, col, vertex_colors=False):
        V = np.concatenate(self.verts)
        me = C.mesh_from_arrays(name, V, self.faces, materials=materials, smooth=True)
        if vertex_colors:
            attr = me.color_attributes.new(name='Col', type='FLOAT_COLOR', domain='POINT')
            rgba = np.concatenate([np.concatenate(self.colors), np.ones((len(V), 1))], 1)
            attr.data.foreach_set('color', rgba.astype(np.float32).ravel())
        ob = C.object_from_mesh(name, me, col)
        groups = {}
        for i, w in enumerate(self.weights):
            tot = sum(w.values())
            for bone, val in w.items():
                if val <= 1e-4:
                    continue
                g = groups.get(bone) or ob.vertex_groups.new(name=bone)
                groups[bone] = g
                g.add([i], val / tot, 'REPLACE')
        return ob, V


def smooth01(e0, e1, x):
    return float(C.smoothstep(e0, e1, x))


# ----------------------------------------------------------------------------- build
def build_rig(col, sk):
    arm = bpy.data.armatures.new(C.OBJ_RIG)
    rig = bpy.data.objects.new(C.OBJ_RIG, arm)
    col.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    rig.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    for name, (h, t, _parent) in sk.items():
        eb = arm.edit_bones.new(name)
        eb.head, eb.tail, eb.roll = tuple(h), tuple(t), 0.0
        eb.use_deform = True
    for name, (_h, _t, parent) in sk.items():
        if parent:
            arm.edit_bones[name].parent = arm.edit_bones[parent]
            arm.edit_bones[name].use_connect = False
    bpy.ops.object.mode_set(mode='OBJECT')
    rig.display_type = 'WIRE'
    return rig


def build(collection=None):
    col = collection or C.collection('KM placeholder')
    s = C.spec()
    sk = C.skeleton(s)
    em = s['eye_mid']
    (neck_top_c, neck_top_ax), (neck_base_c, neck_base_ax) = C.neck_ellipses(s)
    rig = build_rig(col, sk)

    # colours: sRGB guesses for albedo (the photo's dusk light makes its pixels much darker)
    lin = lambda rgb: tuple(float(x) for x in C.srgb_to_linear(np.array(rgb) / 255.0))  # noqa: E731
    skin_c, hood_c, hair_c = lin((206, 146, 122)), lin((92, 64, 48)), lin((38, 28, 26))
    mat_skin = C.pbr_material(C.MAT_SKIN, base_color=skin_c, roughness=0.55, specular_level=0.45, double_sided=True)
    mat_eye = C.pbr_material(C.MAT_EYE, base_color=(1.0, 1.0, 1.0), vertex_color='Col', roughness=0.12)
    mat_hair = C.pbr_material(C.MAT_HAIR_CAP, base_color=hair_c, roughness=0.6, specular_level=0.35, double_sided=True)
    mat_hood = C.pbr_material(C.MAT_HOODIE, base_color=hood_c, roughness=0.95, specular_level=0.25)

    up = np.array([0.0, 0.0, 1.0])

    # --- KM_Head: head ellipsoid, nose, neck tube, lids (blink shape keys) ---------------------
    head = Part()
    hc = np.array([em[0], 0.0, 1.650])
    hv, hf = sphere_rings(hc, (0.074, 0.096, 0.110), up, list(np.linspace(0, 180, 37)), 56)
    hf = orient_outward(hv, hf, lambda p: hc)
    # eye sockets: push the face back around each eyeball so ~7 mm of it shows between the lids
    for side in ('L', 'R'):
        c = s[f'eye_center_{side}']
        d = np.hypot(hv[:, 0] - c[0], (hv[:, 2] - c[2]) * 1.35)
        front = hv[:, 1] < c[1] + 0.02
        fall = np.clip(1 - (d / 0.024) ** 2, 0, None) ** 2
        hv[:, 1] += np.where(front, 0.0075 * fall, 0.0)
    head.add(hv, hf, {C.BONE_HEAD: 1.0}, tag='head')

    nc = np.array([em[0] + 0.001, -0.093, 1.628])
    nv, nf = sphere_rings(nc, (0.013, 0.022, 0.030), up, list(np.linspace(0, 180, 13)), 20)
    head.add(nv, orient_outward(nv, nf, lambda p: nc), {C.BONE_HEAD: 1.0}, tag='nose')

    # neck: elliptic tube through the two spec ellipses, from inside the torso to inside the head
    z_b, z_t = neck_base_c[2], neck_top_c[2]
    zs = np.linspace(1.40, 1.62, 12)
    n_seg = 28
    ring_v = []
    for z in zs:
        t = (z - z_b) / (z_t - z_b)
        cen = neck_base_c + (neck_top_c - neck_base_c) * t
        ax = np.clip(neck_base_ax + (neck_top_ax - neck_base_ax) * t, 0.045, 0.075) * 0.97
        for k in range(n_seg):
            a = 2 * math.pi * k / n_seg
            ring_v.append([cen[0] + ax[0] * math.cos(a), cen[1] + ax[1] * math.sin(a), z])
    ring_v = np.array(ring_v)
    tube_f = [(i * n_seg + k, i * n_seg + (k + 1) % n_seg, (i + 1) * n_seg + (k + 1) % n_seg, (i + 1) * n_seg + k)
              for i in range(len(zs) - 1) for k in range(n_seg)]

    def neck_axis_point(p):
        t = (p[2] - z_b) / (z_t - z_b)
        c = neck_base_c + (neck_top_c - neck_base_c) * t
        return np.array([c[0], c[1], p[2]])

    def neck_w(p):
        z = p[2]
        to_neck = smooth01(1.43, 1.49, z)
        to_head = smooth01(1.55, 1.60, z)
        return {C.BONE_CHEST: 1 - to_neck, C.BONE_NECK: to_neck * (1 - to_head), C.BONE_HEAD: to_head}

    head.add(ring_v, orient_outward(ring_v, tube_f, neck_axis_point), neck_w, tag='neck')

    lid_idx = {}
    blink_rot = {}
    for side in ('L', 'R'):
        c = s[f'eye_center_{side}']
        g = unit(s[f'gaze_{side}'])
        u = unit(up - (up @ g) * g)
        n = unit(np.cross(u, g))                      # rotating u about n moves it toward g
        d_up = math.cos(math.radians(110)) * g + math.sin(math.radians(110)) * u
        d_lo = math.cos(math.radians(110)) * g - math.sin(math.radians(110)) * u
        thetas = list(np.linspace(0, 75, 11))
        uv_, uf = sphere_rings(c, LID_R_UPPER, d_up, thetas, 28, ref=g)
        lid_idx[side] = head.add(uv_, orient_outward(uv_, uf, lambda p, c=c: c), {C.BONE_HEAD: 1.0}, tag=f'lid_up_{side}')
        lv, lf = sphere_rings(c, LID_R_LOWER, d_lo, thetas, 28, ref=g)
        head.add(lv, orient_outward(lv, lf, lambda p, c=c: c), {C.BONE_HEAD: 1.0}, tag=f'lid_lo_{side}')
        blink_rot[side] = (c, n)

    ob_head, V_head = head.build(C.OBJ_HEAD, [mat_skin], col)
    ob_head.shape_key_add(name='Basis', from_mix=False)
    for side, key_name in (('L', C.MORPH_BLINK_L), ('R', C.MORPH_BLINK_R)):
        kb = ob_head.shape_key_add(name=key_name, from_mix=False)
        co = V_head.copy()
        idx = lid_idx[side]
        c, n = blink_rot[side]
        co[idx] = rotate(V_head[idx], c, n, math.radians(LID_CLOSE_DEG))
        kb.data.foreach_set('co', co.astype(np.float32).ravel())
        kb.slider_min, kb.slider_max, kb.value = 0.0, 1.0, 0.0

    # --- KM_Eye_L / KM_Eye_R: eyeballs with iris + pupil rings around the gaze axis -----------
    eyes = {}
    for side, obj_name, bone in (('L', C.OBJ_EYE_L, C.BONE_EYE_L), ('R', C.OBJ_EYE_R, C.BONE_EYE_R)):
        c = s[f'eye_center_{side}']
        g = unit(s[f'gaze_{side}'])
        thetas = [0, 5, 10, 12, 15, 20, 25, 27.5, 29.5, 33, 40, 50, 62, 75, 90, 110, 130, 150, 165, 180]
        ev, ef = sphere_rings(c, C.EYEBALL_RADIUS, g, thetas, 32)
        ang = np.degrees(np.arccos(np.clip(((ev - c) / C.EYEBALL_RADIUS) @ g, -1, 1)))
        pupil, iris, sclera = np.array([0.01, 0.01, 0.01]), np.array([0.10, 0.045, 0.02]), np.array([0.78, 0.74, 0.72])
        colr = np.where((ang < 11)[:, None], pupil, np.where((ang < 28.5)[:, None], iris, sclera))
        part = Part()
        part.add(ev, orient_outward(ev, ef, lambda p, c=c: c), {bone: 1.0}, color=colr)
        eyes[obj_name], _ = part.build(obj_name, [mat_eye], col, vertex_colors=True)

    # --- KM_HairCap: cut ellipsoid over the cranium ------------------------------------------
    # rings run from the crown down to a hairline (a tilted, side-lowered cut), so the rim is clean
    cc = np.array([em[0], 0.004, 1.684])
    cax = np.array([0.100, 0.110, 0.092])

    def cut_gap(p):   # > 0 above the hairline
        return p[2] - (em[2] + 0.028 - 0.40 * (p[1] - em[1]) - 0.5 * max(abs(p[0] - em[0]) - 0.05, 0.0))

    n_seg, n_ring = 56, 18
    cv = [cc + cax * np.array([0.0, 0.0, 1.0])]
    for k in range(n_seg):
        phi = 2 * math.pi * k / n_seg
        on = lambda th: cc + cax * np.array([math.sin(th) * math.cos(phi), math.sin(th) * math.sin(phi), math.cos(th)])  # noqa: E731
        lo, hi = 0.0, math.pi
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if cut_gap(on(mid)) > 0 else (lo, mid)
        cv.append([on(lo * i / n_ring) for i in range(1, n_ring + 1)])
    ring = np.array(cv[1:])                          # (n_seg, n_ring, 3)
    cv = np.concatenate([cv[0][None], ring.transpose(1, 0, 2).reshape(-1, 3)])
    vid = lambda i, k: 1 + i * n_seg + (k % n_seg)  # noqa: E731  (ring i = 0..n_ring-1)
    cf = [(0, vid(0, k), vid(0, k + 1)) for k in range(n_seg)]
    cf += [(vid(i, k), vid(i + 1, k), vid(i + 1, k + 1), vid(i, k + 1)) for i in range(n_ring - 1) for k in range(n_seg)]
    hair = Part()
    hair.add(cv, orient_outward(cv, cf, lambda p: cc), {C.BONE_HEAD: 1.0})
    ob_hair, _ = hair.build(C.OBJ_HAIR_CAP, [mat_hair], col)

    # --- KM_Hoodie: rounded box torso, z 0.95 -> sloped shoulders ----------------------------
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=2.0)
    bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=9, use_grid_fill=True)
    bm.verts.ensure_lookup_table()
    P = np.array([v.co[:] for v in bm.verts])
    F = [tuple(v.index for v in f.verts) for f in bm.faces]
    bm.free()
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    S = np.stack([x * np.sqrt(np.clip(1 - y * y / 2 - z * z / 2 + y * y * z * z / 3, 0, None)),
                  y * np.sqrt(np.clip(1 - z * z / 2 - x * x / 2 + z * z * x * x / 3, 0, None)),
                  z * np.sqrt(np.clip(1 - x * x / 2 - y * y / 2 + x * x * y * y / 3, 0, None))], 1)
    R = P * 0.62 + S * 0.38
    R /= np.abs(R).max(0)
    tx = R[:, 0] * 0.235
    ty = -0.005 + R[:, 1] * 0.115
    top = 1.445 - 0.065 * C.smoothstep(0.05, 0.235, np.abs(tx))
    tz = 0.95 + (R[:, 2] + 1) / 2 * (top - 0.95)
    TV = np.stack([tx, ty, tz], 1)
    tcen = np.array([0.0, -0.005, 1.19])

    def torso_w(p):
        ax, zz = abs(p[0]), p[2]
        sfx = '.L' if p[0] > 0 else '.R'
        chest = smooth01(1.12, 1.30, zz)
        sh = smooth01(0.07, 0.15, ax) * smooth01(1.28, 1.40, zz)
        arm = smooth01(0.16, 0.22, ax) * (1 - smooth01(1.34, 1.42, zz))
        core = max(1e-3, 1 - sh - arm)
        return {C.BONE_SPINE: core * (1 - chest), C.BONE_CHEST: core * chest,
                f'shoulder{sfx}': sh, f'upper_arm{sfx}': arm}

    torso = Part()
    torso.add(TV, orient_outward(TV, F, lambda p: tcen), torso_w)
    ob_hood, _ = torso.build(C.OBJ_HOODIE, [mat_hood], col)

    # --- skin everything to the rig ----------------------------------------------------------
    objs = {C.OBJ_RIG: rig, C.OBJ_HEAD: ob_head, C.OBJ_HAIR_CAP: ob_hair, C.OBJ_HOODIE: ob_hood, **eyes}
    for ob in objs.values():
        if ob is rig:
            continue
        ob.parent = rig
        mod = ob.modifiers.new('Armature', 'ARMATURE')
        mod.object = rig

    # --- root extras (glTF node extras of KM_Rig; also scene extras) -------------------------
    extras = {
        'photo_origin_world': [float(v) for v in C.CHAR_ORIGIN_WORLD],
        'photo_camera': {'location': [float(v) for v in C.CAM_WORLD], 'pitch_deg': C.CAM_PITCH_DEG,
                         'lens_mm': C.CAM_LENS_MM, 'sensor_mm': C.CAM_SENSOR_MM, 'sensor_fit': 'VERTICAL',
                         'width': C.IMG_W, 'height': C.IMG_H},
        'km_placeholder': 1,
    }
    for k, v in extras.items():
        rig[k] = v
        bpy.context.scene[k] = v
    return objs


def export_glb(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action='DESELECT')
    bpy.ops.export_scene.gltf(
        filepath=str(path), export_format='GLB', use_selection=False,
        export_yup=True, export_apply=False, export_extras=True,
        export_cameras=False, export_lights=False,
        export_skins=True, export_def_bones=False, export_rest_position_armature=True,
        export_influence_nb=4, export_armature_object_remove=False,
        export_morph=True, export_morph_normal=True, export_morph_tangent=False, export_try_sparse_sk=False,
        export_animations=False,
        export_texcoords=True, export_normals=True, export_tangents=False,
        export_vertex_color='MATERIAL', export_all_vertex_colors=False,
        export_materials='EXPORT', export_image_format='AUTO',
    )
    return path


def report(objs):
    total = 0
    for name, ob in objs.items():
        if ob.type != 'MESH':
            continue
        me = ob.data
        tris = sum(len(p.vertices) - 2 for p in me.polygons)
        total += tris
        keys = [k.name for k in me.shape_keys.key_blocks] if me.shape_keys else []
        print(f'  {name}: {len(me.vertices)} verts, {tris} tris, groups {[g.name for g in ob.vertex_groups]}, keys {keys}')
    print(f'  total triangles: {total}')


def render_previews(samples):
    PREVIEW.mkdir(parents=True, exist_ok=True)
    C.cycles_settings(samples, transparent=True)
    C.setup_preview_world()
    cam = C.photo_camera()
    head = bpy.data.objects[C.OBJ_HEAD]
    keys = head.data.shape_keys.key_blocks
    p_open = C.render_to(PREVIEW / 'render_open.png', cam)
    keys[C.MORPH_BLINK_L].value = keys[C.MORPH_BLINK_R].value = 1.0
    C.render_to(PREVIEW / 'render_blink.png', cam)
    keys[C.MORPH_BLINK_L].value = keys[C.MORPH_BLINK_R].value = 0.0
    # overlay: render (alpha-over) at 65 % on the photo, for the alignment check
    r = C.read_image(p_open)
    ph = C.photo()
    a = r[..., 3:4] * 0.65
    C.save_png(PREVIEW / 'overlay.png', r[..., :3] * a + ph * (1 - a))
    print(f'previews: {PREVIEW}')


def main():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(C.ROOT / 'web' / 'placeholder.glb'))
    ap.add_argument('--no-render', action='store_true')
    ap.add_argument('--samples', type=int, default=24)
    args = ap.parse_args(argv)
    C.reset_scene()
    objs = build()
    report(objs)
    out = export_glb(args.out)
    print(f'exported {out} ({out.stat().st_size / 1024:.0f} KB)')
    if not args.no_render:
        render_previews(args.samples)


if __name__ == '__main__':
    main()
