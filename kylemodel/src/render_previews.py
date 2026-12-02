"""Cycles previews of the assembled character: photo match, turnaround, blink, breath.

$BLENDER -b kylemodel.blend --python-exit-code 1 --python src/render_previews.py -- \
        [--samples 96] [--only photo,turn,blink,breath] [--look web|cycles] [--capture previews/<name>.png] \
        [--allow-degraded]
(= npm run previews -- [flags]; build_character.py --previews runs it after a successful build)

THE LIKENESS REFERENCE IS THE BROWSER CAPTURE (web/?capture=<name>, written to previews/<name>.png),
not these renders. Every image except _photo_render.png carries a note saying which look it shows and which
build it is (the first 12 hex digits of kylemodel.glb's sha256 and its date; a band appended below the render;
on photo_match.png, which keeps the photo's size, over the sky at the top). previews.json next to the images
records the build (GLB and .blend sha256, extras.build), the look, the samples and the render times.

The .blend must be the shipped kylemodel.glb's build (the build writes both): its scene extras are compared with
the GLB's (sources, inputs, calibration, flags, head textures); a mismatch fails (see STRICT below).

--look web (default, previews/): imitates how three.js renders the GLB, which is what the textures are
  calibrated for:
  * image-based light with no shadows or inter-reflections between the character's parts: the KM_ meshes
    are seen by camera rays only, so every surface receives the whole subject light (three.js's IBL has
    no occlusion);
  * the glTF occlusion maps (Skin: head_orm R; Eye) scale all light the material reflects, as three.js's
    aoMap does for the IBL's diffuse and specular; the hoodie/tee vertex AO is in their base colour in
    both renderers;
  * no subsurface scattering (three.js has none);
  * the viewer's alpha handling, from the build's web contract (scene extras 'web_contract': alpha_cutoff, which
    the GLB's materials carry, and coverage_materials, drawn with fractional alpha = partial transparency in
    Cycles); web/character.js's ALPHA_CUTOFF / COVERAGE_MATERIALS, where it still defines them, must agree.
  Not imitated: three.js reads alpha from mipmaps with alpha-to-coverage (fuller, dithered strand
  edges), its PMREM light probe, and the environment's scenery around Kyle (this light is ?noenv's:
  the sky light x subject gain over the straw ground).
--look cycles (previews/cycles/): physically lit (real occlusion, SSS). NOT the web look: the photo's
  own shading is in the skin and hair textures (they are delit with the unoccluded light, which is what
  three.js renders), so Cycles darkens again what the photo already shows dark - in the 2026-11-27
  build the ears under the hair by ~50 sRGB levels, the lower side hair inside the hood to near black
  (it read as missing on a black background), the neck by ~17 and the face by ~14.
  Cycles ignores glTF occlusion maps, so a material that carries more than occlusion in its map (the
  fleece: hoodie.py puts the photo's shading there and raises its albedo and specular by the material's
  km_fleece_headroom so the map can also brighten) is scaled back by 1 / headroom (its look before the
  photo shading; Cycles' own occlusion is real).

STRICT (common.STRICT; set unless --allow-degraded): what the web look reads from web/character.js (the breathing
parameters and the lines of _apply() it mirrors, the alpha constants) and the .blend/GLB pairing are checked;
anything missing or contradicting fails the run (common.degraded -> exit 1) instead of rendering with guesses.

Outputs:
* _photo_render.png        the photo camera, character alone (transparent), 1086x1448, unlabelled
* photo_match.png          the render composited over the photo
* photo_side_by_side.png   photo | render [| browser capture, with --capture] (head and shoulders)
* turn_*.png               3/4 left/right, profile right, back, low front (character alone)
* blink_*.png              eye close-ups at blink weight w = 0, 0.35, 0.5, 1, with the arc correctives
                           blink_*_mid at 4w(1-w) as web/character.js drives them (GLB extras 'morphs')
* breath_{rest,in}_*.png   breath value 0 and 1 (the peak of a normal breath) with web/character.js's
                           breathing (its parameters, armsHang included, are read from the file; the motion
                           mirrors its _apply(), checked against the lines it mirrors), front and 3/4 right
* previews.json            the build these images show, the settings and the render times
Never saves the .blend: the look changes materials and ray visibility in memory only.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import time
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

OUT = C.PREVIEW_DIR
NOTES = {
    'web': ('Cycles preview, WEB LOOK (as three.js renders the GLB: no shadows between parts, glTF occlusion maps, '
            'no SSS, the viewer\'s alpha cut-offs). Likeness reference: the browser capture (web/?capture).'),
    'cycles': ('Cycles preview, PHYSICAL LOOK (real occlusion + SSS): NOT how the site renders - ears, lower side hair '
               'and neck come out too dark. Likeness reference: the browser capture (web/?capture).'),
}
WEB_ALPHA_DEFAULT = ({'Hair': 0.3}, ['Lashes'])     # only with --allow-degraded, when nothing else says
BREATH_DEFAULT = {'chestSide': 0.010, 'chestForward': 0.014, 'chestExtensionDeg': 0.35, 'shoulderRise': 0.0025,
                  'neckCounter': 1.0}
# the lines of web/character.js _apply() whose motion breath_pose() mirrors
BREATH_CODE = ('this._rotate(b.chest, -ext, 0, 0)', '_scaleChest(1 + P.chestSide * v, 1 + P.chestForward * v)',
               'Math.atan((P.shoulderRise * v) / g.length)', 'this._rotate(b.neck, ext * P.neckCounter, 0, 0)')
ARMS_HANG_CODE = ('this._rotateQ(g.arm, qNet.invert())',)     # params.breath.armsHang (newer character.js)
SIDE_BY_SIDE_CROP = (300, 430, 500, 700)


def log(msg):
    print(f'[previews] {msg}', flush=True)


def degraded(msg):
    """A guess instead of a reading: fails under common.STRICT (DegradedError), else recorded and logged."""
    C.degraded('previews', msg)


def web_source(name):
    p = C.ROOT / 'web' / name
    try:
        return p.read_text()
    except OSError as e:
        degraded(f'{p} not readable ({e}): the web look would use built-in guesses')
        return ''


def scene_extra(key):
    """A root extra of the scene being rendered (the build writes them on the scene and KM_Rig), as plain data."""
    v = bpy.context.scene.get(key) if bpy.context.scene is not None else None
    if v is None:
        rig = bpy.data.objects.get(C.OBJ_RIG)
        v = rig.get(key) if rig is not None else None
    if hasattr(v, 'to_dict'):
        v = v.to_dict()
    elif hasattr(v, 'to_list'):
        v = v.to_list()
    return json.loads(json.dumps(v, default=lambda o: o.to_list() if hasattr(o, 'to_list') else str(o))) if v is not None else None


def character_js_alpha(ch):
    """web/character.js's own ALPHA_CUTOFF / COVERAGE_MATERIALS, where it still defines them: ({}, None) if not."""
    m = re.search(r'\bMATERIALS\s*=\s*\{(.*?)\}', ch, re.S)
    names = dict(re.findall(r"(\w+)\s*:\s*'([^']+)'", m.group(1))) if m else {}

    def material(tok):                      # [MATERIALS.hair] | MATERIALS.hair | 'Hair'
        tok = tok.strip()
        k = re.fullmatch(r'\[?\s*MATERIALS\.(\w+)\s*\]?', tok)
        return names.get(k.group(1)) if k else tok.strip('\'"')
    cut, cov = {}, None
    m = re.search(r'\bALPHA_CUTOFF\s*=\s*\{(.*?)\}', ch, re.S)
    if m:
        for k, v in re.findall(r"(\[[^\]]+\]|'[^']+'|\"[^\"]+\")\s*:\s*([0-9.]+)", m.group(1)):
            if not material(k):
                degraded(f'web/character.js ALPHA_CUTOFF key {k} names no material (MATERIALS = {names})')
                continue
            cut[material(k)] = float(v)
    m = re.search(r'\bCOVERAGE_MATERIALS\s*=\s*\[(.*?)\]', ch, re.S)
    if m:
        cov = [material(t) for t in m.group(1).split(',') if t.strip()]
        if not all(cov):
            degraded(f'web/character.js COVERAGE_MATERIALS {m.group(1).strip()} names unknown materials (MATERIALS = {names})')
            cov = [c for c in cov if c]
    return cut, cov


def web_alpha_handling(character_js=None):
    """How the viewer draws the alpha-tested materials: ({material: cut-off}, [materials drawn as coverage]).
    From the build's web contract (scene extras 'web_contract': alpha_cutoff, which tools/optimize.mjs writes onto
    the GLB's materials, and coverage_materials); glTF's 0.5 for the other MASK materials. web/character.js's own
    ALPHA_CUTOFF / COVERAGE_MATERIALS, where it still defines them, must agree (prepare() applies the lower cut-off
    and its coverage list)."""
    ch = web_source('character.js') if character_js is None else character_js
    js_cut, js_cov = character_js_alpha(ch) if ch else ({}, None)
    contract = scene_extra('web_contract')
    if isinstance(contract, dict) and ('alpha_cutoff' in contract or 'coverage_materials' in contract):
        cut = {str(k): float(v) for k, v in (contract.get('alpha_cutoff') or {}).items()}
        cov = [str(x) for x in (contract.get('coverage_materials') or [])]
        for name, v in js_cut.items():
            if v < cut.get(name, 0.5) - 1e-6:
                degraded(f'web/character.js ALPHA_CUTOFF {name} {v} is below the GLB contract\'s {cut.get(name, 0.5)} '
                         f'(the viewer would cut there): update web_contract (build_character.WEB_CONTRACT) or character.js')
        if js_cov is not None and sorted(js_cov) != sorted(cov):
            degraded(f'web/character.js COVERAGE_MATERIALS {js_cov} differs from the GLB contract\'s {cov}')
        return cut, cov
    # a .blend from before the contract was recorded: the viewer's own constants
    if js_cut or js_cov:
        return js_cut, list(js_cov or [])
    degraded('no web contract in the .blend and no ALPHA_CUTOFF / COVERAGE_MATERIALS in web/character.js: '
             f'guessing {WEB_ALPHA_DEFAULT}')
    return dict(WEB_ALPHA_DEFAULT[0]), list(WEB_ALPHA_DEFAULT[1])


def web_breath_params(character_js=None):
    """web/character.js params.breath (the numbers breath_pose() needs). A missing block, key or mirrored line of
    _apply() is a degraded step (fails under STRICT; else the default is used)."""
    src = web_source('character.js') if character_js is None else character_js
    p = dict(BREATH_DEFAULT)
    m = re.search(r'\bbreath:\s*\{(.*?)\}', src, re.S)
    if not m:
        degraded('web/character.js has no params.breath block: breath_pose() would use '
                 f'{BREATH_DEFAULT}')
    block = m.group(1) if m else ''
    found = dict(re.findall(r'(\w+):\s*(-?\d+(?:\.\d*)?(?:[eE]-?\d+)?)', block))
    for k in p:
        if k in found:
            p[k] = float(found[k])
        elif m:
            degraded(f'web/character.js params.breath has no {k}: breath_pose() would use {p[k]}')
    hang = re.search(r'\barmsHang:\s*(true|false)', block)
    p['armsHang'] = bool(hang and hang.group(1) == 'true')
    for line in BREATH_CODE + (ARMS_HANG_CODE if p['armsHang'] else ()):
        if src and line not in src:
            degraded(f'web/character.js no longer contains "{line}": breath_pose() may not match the web motion '
                     f'(update BREATH_CODE and breath_pose() to the new _apply())')
    return p


# ----------------------------------------------------------------------------- which build
def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def glb_extras(path):
    raw = Path(path).read_bytes()
    n = int.from_bytes(raw[12:16], 'little')
    return json.loads(raw[20:20 + n]).get('scenes', [{}])[0].get('extras', {})


BUILD_KEYS = ('sources', 'inputs', 'flags', 'head_textures', 'degraded')


def build_stamp():
    """{'glb': ..., 'blend': ..., 'build': ..., 'label': 'build <sha12> (<date>)'} of the scene being rendered: the
    shipped kylemodel.glb, checked to come from the same build as this .blend (their extras)."""
    glb = C.ROOT / 'kylemodel.glb'
    blend = Path(bpy.data.filepath) if bpy.data.filepath else C.ROOT / 'kylemodel.blend'
    info = {'glb': None, 'blend': None, 'build': scene_extra('build'), 'calibration': scene_extra('calibration')}
    if blend.exists():
        info['blend'] = {'file': str(blend.name), 'sha256': _sha256(blend)}
    if not glb.exists():
        degraded(f'{glb} is missing: these previews cannot be tied to a shipped build')
        info['label'] = 'build: no kylemodel.glb'
        return info
    st = glb.stat()
    sha = _sha256(glb)
    date = datetime.datetime.fromtimestamp(st.st_mtime).strftime('%Y-%m-%d %H:%M')
    info['glb'] = {'file': glb.name, 'sha256': sha, 'bytes': st.st_size, 'modified': date}
    info['label'] = f'build {sha[:12]} ({date})'
    try:
        ge = glb_extras(glb)
    except (OSError, ValueError) as e:
        degraded(f'{glb} unreadable ({e})')
        return info
    mine, theirs = info['build'] or {}, ge.get('build') or {}
    diff = [k for k in BUILD_KEYS if json.dumps(mine.get(k), sort_keys=True) != json.dumps(theirs.get(k), sort_keys=True)]
    if json.dumps(info['calibration'], sort_keys=True) != json.dumps(ge.get('calibration'), sort_keys=True):
        diff.append('calibration')
    if not mine:
        degraded('the scene has no build extras (not a kylemodel.blend written by build_character.py)')
    elif diff:
        degraded(f'the .blend being rendered is not the build of {glb.name} (extras differ: {diff}): render the '
                 f'kylemodel.blend that was shipped with it (rebuild, then npm run previews)')
    return info


_BREATH = {}


def _breath_params():
    if not _BREATH:
        _BREATH.update(web_breath_params())
    return _BREATH


# ----------------------------------------------------------------------------- the web look
def character_meshes():
    return [o for o in bpy.data.objects if o.type == 'MESH' and o.name.startswith('KM_')]


def apply_web_look():
    """Make Cycles render the character as three.js does (see the module docstring)."""
    meshes = character_meshes()
    for o in meshes:                         # camera rays only: no shadows, no inter-reflection between parts
        o.visible_shadow = False
        o.visible_diffuse = False
        o.visible_glossy = False
        o.visible_transmission = False
        o.visible_volume_scatter = False
    mats = {s.material for o in meshes for s in o.material_slots if s.material and s.material.node_tree}
    occluded, cut, covered = [], {}, []
    cutoffs, coverage = web_alpha_handling()
    for mat in mats:
        nt = mat.node_tree
        for n in nt.nodes:
            if n.type == 'BSDF_PRINCIPLED':
                n.inputs['Subsurface Weight'].default_value = 0.0
        # the glTF occlusion map scales everything the material reflects (an IBL has no direct light)
        grp = next((n for n in nt.nodes if n.type == 'GROUP' and n.node_tree is not None
                    and n.node_tree.name.startswith('glTF Material Output') and n.inputs.get('Occlusion')
                    and n.inputs['Occlusion'].is_linked), None)
        out = next((n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL' and n.is_active_output), None)
        if grp is not None and out is not None and out.inputs['Surface'].is_linked:
            black = nt.nodes.new('ShaderNodeEmission')
            black.inputs['Strength'].default_value = 0.0
            mix = nt.nodes.new('ShaderNodeMixShader')
            nt.links.new(grp.inputs['Occlusion'].links[0].from_socket, mix.inputs['Fac'])
            nt.links.new(black.outputs['Emission'], mix.inputs[1])
            nt.links.new(out.inputs['Surface'].links[0].from_socket, mix.inputs[2])
            nt.links.new(mix.outputs['Shader'], out.inputs['Surface'])
            occluded.append(mat.name)
        # alpha clip: Alpha -> ROUND (cut-off 0.5) -> BSDF; the viewer lowers the cut-off for some materials and
        # draws others as coverage (fractional alpha, which Cycles renders as partial transparency)
        for n in list(nt.nodes):
            if n.type != 'MATH' or n.operation != 'ROUND':
                continue
            if mat.name in coverage and n.inputs[0].is_linked:
                src = n.inputs[0].links[0].from_socket
                for l in list(n.outputs[0].links):
                    nt.links.new(src, l.to_socket)
                covered.append(mat.name)
            elif mat.name in cutoffs:
                n.operation = 'GREATER_THAN'
                n.inputs[1].default_value = cutoffs[mat.name]
                cut[mat.name] = cutoffs[mat.name]
    for name in sorted(set(cutoffs) | set(coverage)):
        if name not in cut and name not in covered:
            degraded(f'{name}: no such material with an alpha clip (Alpha -> ROUND) to apply the viewer\'s alpha handling to')
    log(f'web look: {len(meshes)} meshes camera-only, occlusion maps on {sorted(occluded)}, alpha cut-offs {cut}, '
        f'coverage {sorted(set(covered))}, no SSS')


def apply_cycles_look():
    """Undo the fleece headroom for Cycles, which ignores occlusion maps (see the module docstring)."""
    done = {}
    mats = {s.material for o in character_meshes() for s in o.material_slots if s.material and s.material.node_tree}
    for mat in sorted(mats, key=lambda m: m.name):
        k = float(mat.get('km_fleece_headroom', 1.0) or 1.0)
        if k == 1.0:
            continue
        nt = mat.node_tree
        bsdfs = [n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED']
        if not bsdfs:
            degraded(f'{mat.name}: km_fleece_headroom {k} but no Principled BSDF to scale back')
            continue
        for b in bsdfs:
            col, spec = b.inputs['Base Color'], b.inputs['Specular IOR Level']
            if col.is_linked:
                m = nt.nodes.new('ShaderNodeVectorMath')
                m.operation = 'SCALE'
                m.inputs['Scale'].default_value = 1.0 / k
                nt.links.new(col.links[0].from_socket, m.inputs[0])
                nt.links.new(m.outputs['Vector'], col)
            else:
                v = col.default_value
                col.default_value = (v[0] / k, v[1] / k, v[2] / k, v[3])
            if spec.is_linked:
                m = nt.nodes.new('ShaderNodeMath')
                m.operation = 'MULTIPLY'
                m.inputs[1].default_value = 1.0 / k
                nt.links.new(spec.links[0].from_socket, m.inputs[0])
                nt.links.new(m.outputs['Value'], spec)
            else:
                spec.default_value = spec.default_value / k
        done[mat.name] = k
    log(f'cycles look: fleece headroom undone on {done}')


# ----------------------------------------------------------------------------- poses (web/character.js)
def set_blink(v):
    """Blink weight v on blink_L/R and the arc correctives blink_*_mid at 4v(1-v), as character.js does
    (GLB extras 'morphs'); without them the pupil pokes through the lid around v 0.35-0.5."""
    mid = 4.0 * v * (1.0 - v)
    for o in bpy.data.objects:
        if o.type == 'MESH' and o.data.shape_keys:
            for kb in o.data.shape_keys.key_blocks:
                if kb.name in (C.MORPH_BLINK_L, C.MORPH_BLINK_R):
                    kb.value = v
                elif kb.name in (C.MORPH_BLINK_L + '_mid', C.MORPH_BLINK_R + '_mid'):
                    kb.value = mid


def _rotate_model(pb, q_model):
    """Pose a bone by a rotation given in model (armature) space about its head, expressed in the bone's
    rest frame - character.js _rotateQ: q_local = rest^-1 * q * rest."""
    rest = pb.bone.matrix_local.to_quaternion()
    pb.rotation_mode = 'QUATERNION'
    pb.rotation_quaternion = rest.inverted() @ q_model @ rest


def breath_pose(rig, v):
    """web/character.js _apply() at breath value v (1 = the peak of a normal breath), everything else at
    rest. Its model space is three.js's (x = Kyle's left, y up, z forward): pitch about x is pitch about
    Blender x, roll about three's z is roll about Blender -y."""
    from mathutils import Quaternion, Vector
    if rig is None:
        return
    P = _breath_params()
    pb = rig.pose.bones
    for b in pb:
        b.rotation_mode = 'QUATERNION'
        b.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        b.location = (0.0, 0.0, 0.0)
        b.scale = (1.0, 1.0, 1.0)
    ext = math.radians(P['chestExtensionDeg']) * v
    chest = pb.get(C.BONE_CHEST)
    if chest is not None:
        _rotate_model(chest, Quaternion((1.0, 0.0, 0.0), -ext))     # the top of the chest tips back
        # expand along the chest's local axes closest to Kyle's left-right and to his facing direction
        R = chest.bone.matrix_local.to_3x3()
        axes = [R.col[i] for i in range(3)]
        side = max(range(3), key=lambda i: abs(axes[i].x))
        a, b = [i for i in range(3) if i != side]
        fwd = a if abs(axes[a].y) >= abs(axes[b].y) else b
        s = [1.0, 1.0, 1.0]
        s[side] = 1.0 + P['chestSide'] * v
        s[fwd] = 1.0 + P['chestForward'] * v
        chest.scale = s
        # direct children keep their shape: scale diag(Rc^T S^-1 Rc), Rc = rest rotation in the chest frame
        for ch in chest.children:
            Rc = (chest.bone.matrix_local.inverted() @ ch.bone.matrix_local).to_3x3()
            ch.scale = [sum(Rc[j][i] ** 2 / s[j] for j in range(3)) for i in range(3)]
    for side_ in ('L', 'R'):
        sh, arm = pb.get(f'shoulder.{side_}'), pb.get(f'upper_arm.{side_}')
        if sh is None:
            continue
        d = (arm.bone.head_local - sh.bone.head_local) if arm is not None else Vector((0.145 if side_ == 'L' else -0.145, 0, 0))
        length = max(0.05, math.hypot(d.x, d.z))          # three's (x, y) = Blender's (x, z)
        sign = math.copysign(1.0, d.x) if d.x else (1.0 if side_ == 'L' else -1.0)
        roll = sign * math.atan(P['shoulderRise'] * v / length)
        q_roll = Quaternion((0.0, -1.0, 0.0), roll)
        _rotate_model(sh, q_roll)                               # lifts the outer end
        if P['armsHang'] and arm is not None and arm.parent == sh:
            # newer character.js: the arm rises with the shoulder but keeps its rest orientation (its parents'
            # rotations, chest extension x shoulder roll, undone)
            q_net = (Quaternion((1.0, 0.0, 0.0), -ext) @ q_roll) if (chest is not None and sh.parent == chest) else q_roll
            _rotate_model(arm, q_net.inverted())
    neck = pb.get(C.BONE_NECK)
    if neck is not None:
        _rotate_model(neck, Quaternion((1.0, 0.0, 0.0), ext * P['neckCounter']))   # the head stays level
    bpy.context.view_layer.update()


# ----------------------------------------------------------------------------- images (numpy + OIIO: no node)
def label(text, width, size=13, pad=6):
    """White text, word-wrapped to `width`, on a transparent strip: (h, width, 4) float."""
    import blf
    import imbuf
    fid = 0
    blf.size(fid, size)
    lines, cur = [], ''
    for word in text.split():
        trial = (cur + ' ' + word).strip()
        if cur and blf.dimensions(fid, trial)[0] > width - 2 * pad:
            lines.append(cur)
            cur = word
        else:
            cur = trial
    lines.append(cur)
    lh = int(round(size * 1.35))
    h = lh * len(lines) + 2 * pad
    ib = imbuf.new((width, h))
    blf.color(fid, 1.0, 1.0, 1.0, 1.0)
    with blf.bind_imbuf(fid, ib, display_name='sRGB'):
        for i, line in enumerate(lines):
            blf.position(fid, pad, h - pad - (i + 1) * lh + int(lh * 0.28), 0)
            blf.draw_buffer(fid, line)
    fd, tmp = tempfile.mkstemp(suffix='.png')
    os.close(fd)
    try:
        imbuf.write(ib, filepath=tmp)
        arr = C.read_image(tmp)
    finally:
        os.unlink(tmp)
    if arr.shape[2] == 3:
        arr = np.concatenate([arr, arr[..., :1]], -1)
    return arr


def band(text, width):
    """The label on a dark band: (h, width, 3)."""
    lab = label(text, width)
    a = lab[..., 3:4]
    return 0.08 * (1 - a) + lab[..., :3] * a


def stamp(path, text, over_top=False):
    """Add a note to an image: a dark band with white text appended below it (nothing hidden), or with
    over_top laid over its top rows (keeps the size: photo_match.png stays aligned with the photo, and
    its top rows are sky)."""
    img = C.read_image(path)
    lab = label(text, img.shape[1])
    ta = lab[..., 3:4]
    if over_top:
        h = min(lab.shape[0], img.shape[0])
        seg = img[:h].copy()
        seg[..., :3] = (seg[..., :3] * 0.2) * (1 - ta[:h]) + lab[:h, :, :3] * ta[:h]
        if seg.shape[2] > 3:
            seg[..., 3] = np.maximum(np.maximum(seg[..., 3], 0.85), ta[:h, :, 0])
        img[:h] = seg
    else:
        strip = np.concatenate([0.08 * (1 - ta) + lab[..., :3] * ta, np.ones_like(ta)], -1)[..., :img.shape[2]]
        img = np.vstack([img, strip])
    C.save_png(path, img)


def composite_over_photo(render_png, out_png):
    """Straight-alpha render over the photo (sRGB, as sharp's composite does)."""
    r = C.read_image(render_png)
    photo = C.photo()
    a = r[..., 3:4] if r.shape[2] > 3 else np.ones(r.shape[:2] + (1,))
    C.save_png(out_png, r[..., :3] * a + photo * (1 - a))


def side_by_side(images, out_png, crop, note):
    x, y, w, h = crop
    gap = 6
    tiles = []
    for p in images:
        im = C.read_image(p)
        if im.shape[2] > 3:                  # flatten over the photo's dark grey (only a capture has alpha)
            im = im[..., :3] * im[..., 3:4] + 0.1 * (1 - im[..., 3:4])
        tiles.append(im[y:y + h, x:x + w, :3])
    W = len(tiles) * w + (len(tiles) - 1) * gap
    canvas = np.full((h, W, 3), 0.067)
    for i, t in enumerate(tiles):
        canvas[:, i * (w + gap):i * (w + gap) + w] = t
    C.save_png(out_png, np.vstack([canvas, band(note, W)]))


# ----------------------------------------------------------------------------- main
def render_all(built=None, samples=96, only=None, look='web', capture=None):
    t_all = time.time()
    only = set(only or ['photo', 'turn', 'blink', 'breath'])
    if look not in NOTES:
        raise ValueError(f'--look must be one of {sorted(NOTES)}')
    out = OUT if look == 'web' else OUT / 'cycles'
    out.mkdir(parents=True, exist_ok=True)
    stamp_info = build_stamp()
    note = f'{stamp_info["label"]}. {NOTES[look]}'
    log(f'{look} look of {stamp_info["label"]} -> {out}')
    seconds = {}

    def render(path, camera, resolution):
        t = time.time()
        r = C.render_to(path, camera=camera, resolution=resolution)
        seconds[Path(path).name] = round(time.time() - t, 2)
        return r

    C.setup_subject_world()
    C.cycles_settings(samples=samples, transparent=True)
    if look == 'web':
        apply_web_look()
    else:
        apply_cycles_look()
    set_blink(0.0)
    s = C.spec()
    em = s['eye_mid']
    rig = bpy.data.objects.get(C.OBJ_RIG)
    breath_pose(rig, 0.0)
    if 'photo' in only:
        cam = C.photo_camera()
        raw = render(out / '_photo_render.png', cam, (C.IMG_W, C.IMG_H))
        composite_over_photo(raw, out / 'photo_match.png')
        stamp(out / 'photo_match.png', note, over_top=True)
        panels = [C.PHOTO, out / 'photo_match.png']
        if capture:
            cap = Path(capture)
            cap = cap if cap.is_absolute() or cap.exists() else C.ROOT / cap
            shape = C.read_image(cap).shape[:2] if cap.exists() else None
            if shape == (C.IMG_H, C.IMG_W):
                panels.append(cap)
            else:
                log(f'WARNING: --capture {capture}: not a {C.IMG_W}x{C.IMG_H} photo-framing capture ({shape}); left out')
        side_by_side(panels, out / 'photo_side_by_side.png', SIDE_BY_SIDE_CROP,
                     'photo | Cycles render' + (' | browser capture' if len(panels) > 2 else '') + '. ' + note)
    if 'turn' in only:
        tgt = em + np.array([0.0, 0.07, -0.10])
        for name, (yaw, pitch, dist) in {'turn_q_L': (32, 3, 1.05), 'turn_q_R': (-32, 3, 1.05),
                                          'turn_profile_R': (-88, 2, 1.05), 'turn_back': (180, 6, 1.1),
                                          'turn_low': (0, -14, 1.0)}.items():
            yr, pr = math.radians(yaw), math.radians(pitch)
            loc = tgt + dist * np.array([math.sin(yr) * math.cos(pr), -math.cos(yr) * math.cos(pr), math.sin(pr)])
            c2 = C.look_camera('KM ' + name, loc, tgt, lens=70)
            p = render(out / f'{name}.png', c2, (900, 1100))
            stamp(p, note)
    if 'blink' in only:
        tgt = em.copy()
        loc = tgt + np.array([0.0, -0.32, 0.01])
        c3 = C.look_camera('KM eyes', loc, tgt, lens=85)
        for v in (0.0, 0.35, 0.5, 1.0):
            set_blink(v)
            p = render(out / f'blink_{int(round(v * 100)):03d}.png', c3, (900, 420))
            stamp(p, f'blink w = {v:.2f}, blink_*_mid = 4w(1-w) = {4 * v * (1 - v):.2f}. ' + note)
        set_blink(0.0)
    if 'breath' in only and rig is not None:
        tgt = em + np.array([0.0, 0.07, -0.15])
        for v, tag in ((0.0, 'rest'), (1.0, 'in')):
            breath_pose(rig, v)
            for view, yaw in (('front', 0), ('q_R', -35)):
                yr = math.radians(yaw)
                loc = tgt + 0.95 * np.array([math.sin(yr), -math.cos(yr), 0.03])
                c4 = C.look_camera(f'KM breath_{view}', loc, tgt, lens=70)
                p = render(out / f'breath_{tag}_{view}.png', c4, (900, 1000))
                stamp(p, f'breath value {v:.0f} (web/character.js breathing). ' + note)
        breath_pose(rig, 0.0)
    total = round(time.time() - t_all, 1)
    sidecar = {
        'look': look, 'samples': samples, 'only': sorted(only),
        'rendered': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'glb': stamp_info['glb'], 'blend': stamp_info['blend'],
        'build': {k: (stamp_info['build'] or {}).get(k) for k in ('flags', 'sources', 'inputs', 'strict', 'degraded')},
        'degraded_here': [d for d in C.DEGRADED if d.startswith('previews:')],
        'seconds': seconds, 'total_seconds': total,
        'note': 'Cycles previews; the likeness reference is the browser capture (web/?capture)',
    }
    (out / 'previews.json').write_text(json.dumps(sidecar, indent=1) + '\n')
    log(f'-> {out} ({look} look, {stamp_info["label"]}): {len(seconds)} renders in {total} s; previews.json written')
    return sidecar


if __name__ == '__main__':
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    ap = argparse.ArgumentParser(prog='render_previews.py')
    ap.add_argument('--samples', type=int, default=96)
    ap.add_argument('--only', default='photo,turn,blink,breath')
    ap.add_argument('--look', default='web', choices=sorted(NOTES))
    ap.add_argument('--capture', default=None, help='a browser capture at the photo framing for the side-by-side')
    ap.add_argument('--allow-degraded', action='store_true',
                    help='render with guesses where the web code or the build pairing cannot be read (recorded in '
                         'previews.json) instead of failing')
    a = ap.parse_args(argv)
    C.STRICT = not a.allow_degraded
    render_all(samples=a.samples, only=a.only.split(','), look=a.look, capture=a.capture)
