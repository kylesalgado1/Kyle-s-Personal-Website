"""Validate the exported character GLB without Blender or third-party dependencies.

    python3 -m unittest test_kylemodel.py                (from kylemodel/; npm test)

src/build_character.py runs these same tests on its staged output before it moves it into place
(KM_GLB=build/kylemodel.glb KM_RAW_GLB=build/kylemodel.staged.raw.glb).

Checks the contract web/character.js relies on: node and material names, the deform skeleton, the
blink morph targets (on the head and the lashes) and their arc correctives, with every target's
weighting rule in the extras ('morphs'), the root extras for the photo placement and the subject light
(subject_gain = 1 / ENV_E_FRONT, mirrored below), the web contract (extras.web_contract: KyleCharacter.prepare is
required; the hair cards' alphaCutoff is the viewer's), glTF-safe materials (no alpha blending in the file) and
budgets. And the parts the look depends on, which a build can lose without losing a name: the skin's ORM
(roughness + occlusion) and real, full-size textures (not the build's 8x8 placeholders), the eyes' occlusion map,
catchlight texture and clear coat, the hair shell's photo texture with its alpha, the hoodie and tee vertex AO,
the calibration the build applied (sha256 of calibration/), a build without degraded steps, morph normals
without float noise, and the skin weights of everything on the head (read from build/kylemodel.raw.glb: the
shipped GLB is meshopt-compressed).

    KM_CLEAN_BOOTSTRAP=1 python3 -m unittest test_kylemodel.CleanBootstrap -v     (npm run check:bootstrap)

rebuilds from the inputs alone in a temporary copy (about a minute, needs Blender; KM_BOOTSTRAP_DIR=<new
dir> keeps the copy): proves that nothing the build needs is a left-over of an earlier build, and, when the
shipped kylemodel.glb records the same sources, inputs, flags and calibration, that the clean build reproduces it
byte for byte.
"""
import ast
import contextlib
import hashlib
import json
import math
import os
import shutil
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
GLB = Path(os.environ.get('KM_GLB') or ROOT / 'kylemodel.glb')
RAW_GLB = Path(os.environ.get('KM_RAW_GLB') or ROOT / 'build' / 'kylemodel.raw.glb')
CALIBRATION = {'skin_correction': ROOT / 'calibration' / 'skin_correction.npz',
               'material_gains': ROOT / 'calibration' / 'material_gains.json'}
BLENDER = os.environ.get('BLENDER', '/Volumes/Blender/Blender.app/Contents/MacOS/Blender')

MAX_TRIANGLES = 220_000
MAX_FILE_MB = 6                              # 2.8 MB in round 2 (was 4.8 before the normal-map encoding)
MAX_TEXTURES = 16
BONES = ['root', 'spine', 'chest', 'neck', 'head', 'jaw', 'eye.L', 'eye.R', 'shoulder.L', 'shoulder.R',
         'upper_arm.L', 'upper_arm.R']
MESHES_REQUIRED = ['KM_Head', 'KM_Eye_L', 'KM_Eye_R']
MESHES_EXPECTED = ['KM_Lashes', 'KM_Hair', 'KM_HairCap', 'KM_HairShell', 'KM_Hoodie', 'KM_Tee', 'KM_Cords', 'KM_Metal']
MORPHS = ['blink_L', 'blink_R']
MID_RULE = '4*w*(1-w)'                       # web/character.js: blink_*_mid weight from the blink weight w
MODULES = ['eyes', 'hoodie', 'hair', 'hair_shell']
# everything that rides on the head moves with the head and neck only (a chest weight would leave it
# behind when setLookTarget turns the head); the eyeballs ride on their own bones
HEAD_PARTS = {'KM_Hair': {'head', 'neck'}, 'KM_HairCap': {'head', 'neck'}, 'KM_HairShell': {'head', 'neck'},
              'KM_Lashes': {'head', 'neck'}, 'KM_Eye_L': {'eye.L'}, 'KM_Eye_R': {'eye.R'},
              'KM_Head': {'head', 'neck', 'chest', 'jaw'}}
VERTEX_AO = ['KM_Hoodie', 'KM_Tee']
# smallest believable size of a texture (the build's placeholders are 8x8)
MIN_TEXTURE_PX = {('Skin', 'baseColorTexture'): 1024, ('Skin', 'metallicRoughnessTexture'): 256,
                  ('Skin', 'occlusionTexture'): 256, ('Eye', 'occlusionTexture'): 128,
                  ('Eye', 'baseColorTexture'): 256, ('Hair shell', 'baseColorTexture'): 512}
ALPHA_MATERIALS = ['Hair', 'Lashes', 'Hair shell']
# Mirrors of the build's constants: a deliberate change there must be made here too.
ENV_E_FRONT = (0.247, 0.207, 0.261)          # src/common.py: E/pi of the environment light on a camera-facing normal
WEB_CONTRACT = {'prepare': 'web/character.js KyleCharacter.prepare',          # src/build_character.py WEB_CONTRACT
                'subject_light': 'environment IBL x subject_gain',
                'coverage_materials': ['Lashes'],
                'alpha_cutoff': {'Hair': 0.3}}
EYE_CLEARCOAT = (0.05, 0.2)                  # the tear film (build_character scales the eyes' coat to ~0.10)
MORPH_NORMAL_EPS = 1e-3                      # tools/optimize.mjs zeroes morph normal deltas shorter than this

_COMP = {5120: ('b', 1, 127.0), 5121: ('B', 1, 255.0), 5122: ('h', 2, 32767.0), 5123: ('H', 2, 65535.0),
         5125: ('I', 4, None), 5126: ('f', 4, None)}
_NCOMP = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}


def read_glb(path: Path):
    raw = Path(path).read_bytes()
    magic, version, length = struct.unpack_from('<4sII', raw)
    if magic != b'glTF' or version != 2 or length != len(raw):
        raise ValueError(f'{path}: invalid GLB header')
    size, kind = struct.unpack_from('<I4s', raw, 12)
    if kind != b'JSON':
        raise ValueError(f'{path}: missing GLB JSON chunk')
    doc = json.loads(raw[20:20 + size])
    offset = 20 + size
    binary = b''
    if offset < len(raw):
        bsize, bkind = struct.unpack_from('<I4s', raw, offset)
        if bkind != b'BIN\x00' or offset + 8 + bsize != len(raw):
            raise ValueError(f'{path}: invalid GLB binary chunk')
        binary = raw[offset + 8:]
    return doc, binary


def _rows(doc, binary, view_index, byte_offset, fmt, n, count):
    bv = doc['bufferViews'][view_index]
    if 'extensions' in bv:
        raise ValueError('compressed buffer view (read the raw export)')
    size = struct.calcsize('<' + fmt)
    stride = bv.get('byteStride') or size * n
    start = bv.get('byteOffset', 0) + byte_offset
    one = struct.Struct('<' + fmt * n)
    if stride == one.size:
        return list(one.iter_unpack(binary[start:start + one.size * count]))
    return [one.unpack_from(binary, start + i * stride) for i in range(count)]


def accessor(doc, binary, index):
    """Rows of an accessor as tuples of floats (normalized integers mapped to 0..1 or -1..1). Sparse accessors
    (every morph target) are decoded: the base (zeros without a bufferView) with the sparse values substituted.
    Raises ValueError on a meshopt-compressed buffer view (read the raw export for vertex data)."""
    acc = doc['accessors'][index]
    fmt, size, norm = _COMP[acc['componentType']]
    n = _NCOMP[acc['type']]
    if 'bufferView' in acc:
        rows = _rows(doc, binary, acc['bufferView'], acc.get('byteOffset', 0), fmt, n, acc['count'])
    else:
        rows = [(0,) * n] * acc['count']
    sp = acc.get('sparse')
    if sp:
        idx = [r[0] for r in _rows(doc, binary, sp['indices']['bufferView'], sp['indices'].get('byteOffset', 0),
                                   _COMP[sp['indices']['componentType']][0], 1, sp['count'])]
        vals = _rows(doc, binary, sp['values']['bufferView'], sp['values'].get('byteOffset', 0), fmt, n, sp['count'])
        rows = list(rows)
        for i, v in zip(idx, vals):
            rows[i] = v
    if norm and acc.get('normalized'):
        return [tuple(max(v / norm, -1.0) for v in r) for r in rows]
    return [tuple(float(v) for v in r) for r in rows]


def image_info(data: bytes):
    """(format, width, height, has_alpha) of a PNG or WebP from its header, or None."""
    if data[:8] == b'\x89PNG\r\n\x1a\n':
        w, h = struct.unpack('>II', data[16:24])
        return 'png', w, h, data[25] in (4, 6) or b'tRNS' in data[:4096]
    if data[:4] == b'RIFF' and data[8:12] == b'WEBP':
        chunk = data[12:16]
        if chunk == b'VP8X':                                  # extended: flags, then canvas size - 1 (24 bit)
            return ('webp', 1 + int.from_bytes(data[24:27], 'little'), 1 + int.from_bytes(data[27:30], 'little'),
                    bool(data[20] & 0x10))
        if chunk == b'VP8L':                                  # lossless: 14 + 14 bit size - 1, alpha bit
            b = int.from_bytes(data[21:25], 'little')
            return 'webp', (b & 0x3FFF) + 1, ((b >> 14) & 0x3FFF) + 1, bool((b >> 28) & 1)
        if chunk == b'VP8 ':                                  # lossy, no alpha
            return ('webp', int.from_bytes(data[26:28], 'little') & 0x3FFF,
                    int.from_bytes(data[28:30], 'little') & 0x3FFF, False)
    return None


def texture_image(doc, binary, texture_index):
    tex = doc['textures'][texture_index]
    src = tex.get('source')
    for ext in tex.get('extensions', {}).values():
        src = ext.get('source', src)
    img = doc['images'][src]
    bv = doc['bufferViews'][img['bufferView']]
    start = bv.get('byteOffset', 0)
    return img, image_info(binary[start:start + bv['byteLength']])


def root_extras(doc):
    """The build's root extras (on KM_Rig and the scene; mesh nodes carry their own module notes).
    Values stored as JSON strings are parsed, as web/main.js findExtra() does."""
    extras = {}
    for n in doc['nodes']:
        if n.get('name') == 'KM_Rig':
            extras.update(n.get('extras', {}))
    for scene in doc.get('scenes', []):
        extras.update(scene.get('extras', {}))
    for k, v in extras.items():
        if isinstance(v, str) and v[:1] in ('[', '{'):
            with contextlib.suppress(ValueError):
                extras[k] = json.loads(v)
    return extras


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class KyleModelTests(unittest.TestCase):
    doc: dict[str, Any]
    binary: bytes

    @classmethod
    def setUpClass(cls) -> None:
        cls.doc, cls.binary = read_glb(GLB)
        cls.nodes = cls.doc['nodes']
        cls.node_by_name = {n.get('name'): n for n in cls.nodes}
        cls.extras = root_extras(cls.doc)
        cls.mats = {m.get('name'): m for m in cls.doc['materials']}

    def mesh_nodes(self):
        return {n['name']: n for n in self.nodes if 'mesh' in n}

    def targets_by_mesh(self):
        out = {}
        for name, node in self.mesh_nodes().items():
            names = self.doc['meshes'][node['mesh']].get('extras', {}).get('targetNames', [])
            if names:
                out[name] = names
        return out

    # ------------------------------------------------------------- container
    def test_embedded_resources(self) -> None:
        for image in self.doc.get('images', []):
            self.assertIn('bufferView', image)
        for buf in self.doc['buffers']:
            self.assertNotIn('uri', buf)

    def test_geometry_finite(self) -> None:
        for mesh in self.doc['meshes']:
            for prim in mesh['primitives']:
                acc = self.doc['accessors'][prim['attributes']['POSITION']]
                self.assertGreater(acc['count'], 0)
                for lo, hi in zip(acc['min'], acc['max']):
                    self.assertTrue(math.isfinite(lo) and math.isfinite(hi))

    # ------------------------------------------------------------- contract
    def test_required_meshes(self) -> None:
        names = set(self.mesh_nodes())
        for n in MESHES_REQUIRED:
            self.assertIn(n, names)
        missing = [n for n in MESHES_EXPECTED if n not in names]
        self.assertFalse(missing, f'missing parts: {missing}')

    def test_skeleton(self) -> None:
        self.assertTrue(self.doc.get('skins'), 'no skin')
        joint_names = {self.nodes[j].get('name') for s in self.doc['skins'] for j in s['joints']}
        for b in BONES:
            if b == 'root':
                continue
            self.assertIn(b, joint_names)
        for name, node in self.mesh_nodes().items():
            self.assertIn('skin', node, f'{name} is not skinned')

    def test_blink_morphs(self) -> None:
        for name in ('KM_Head', 'KM_Lashes'):
            node = self.mesh_nodes().get(name)
            if node is None:
                continue
            mesh = self.doc['meshes'][node['mesh']]
            targets = mesh.get('extras', {}).get('targetNames', [])
            for m in MORPHS:
                self.assertIn(m, targets, f'{name} lacks morph {m}')
            for prim in mesh['primitives']:
                self.assertEqual(len(prim.get('targets', [])), len(targets))
            weights = mesh.get('weights', [0] * len(targets))
            self.assertTrue(all(abs(w) < 1e-6 for w in weights), f'{name} default morph weights {weights}')

    def test_blink_arc_correctives(self) -> None:
        """The head and the lashes carry blink_L_mid / blink_R_mid (character.js weights them 4w(1-w))."""
        targets = self.targets_by_mesh()
        for mesh in ('KM_Head', 'KM_Lashes'):
            for m in ('blink_L_mid', 'blink_R_mid'):
                self.assertIn(m, targets.get(mesh, []), f'{mesh} lacks {m}')

    def test_morph_rules_in_extras(self) -> None:
        """Every morph target is listed in the extras with how to drive it; the arc correctives say
        whose weight w they follow and that their weight is 4w(1-w) (without it the pupil pokes through
        the lid at w 0.35-0.5)."""
        rules = self.extras.get('morphs')
        self.assertIsInstance(rules, dict, f'extras.morphs must map target -> rule, got {rules!r}')
        for mesh, names in self.targets_by_mesh().items():
            for n in names:
                self.assertIn(n, rules, f'{mesh} target {n} has no rule in extras.morphs')
                self.assertIn(mesh, rules[n].get('meshes', []), f'extras.morphs.{n}.meshes lacks {mesh}')
        for base in MORPHS:
            self.assertEqual(rules[base].get('weight'), 'w', base)
            mid = rules.get(base + '_mid')
            self.assertIsNotNone(mid, f'extras.morphs lacks {base}_mid')
            self.assertEqual(mid.get('of'), base)
            self.assertEqual(str(mid.get('weight')).replace(' ', ''), MID_RULE)

    def test_occlusion_maps(self) -> None:
        """three.js IBL has no occlusion: skin and eyes ship glTF occlusion maps."""
        for n in ('Skin', 'Eye'):
            self.assertIn('occlusionTexture', self.mats[n], f'{n} has no occlusion map')

    def test_skin_orm_and_textures(self) -> None:
        """The skin's head_orm drives roughness (G) and occlusion (R); its base colour, ORM, the eyes' and
        the hair shell's textures are full-size images (the build starts from 8x8 placeholders)."""
        pbr = self.mats['Skin'].get('pbrMetallicRoughness', {})
        self.assertIn('metallicRoughnessTexture', pbr, 'Skin lost its roughness map (head_orm.png)')
        self.assertIn('baseColorTexture', pbr)
        for (mat, slot), min_px in MIN_TEXTURE_PX.items():
            m = self.mats[mat]
            ref = m.get(slot) or m.get('pbrMetallicRoughness', {}).get(slot)
            self.assertIsNotNone(ref, f'{mat} has no {slot}')
            img, info = texture_image(self.doc, self.binary, ref['index'])
            self.assertIsNotNone(info, f'{mat} {slot}: unreadable image {img.get("name")}')
            self.assertGreaterEqual(min(info[1], info[2]), min_px, f'{mat} {slot} {img.get("name")} is {info[1]}x{info[2]}')

    def test_alpha_textures(self) -> None:
        """Hair cards, lashes and the hair shell are alpha-tested: their base colour carries alpha (the
        shell's is the photo's matte: fringe tips, the part)."""
        for name in ALPHA_MATERIALS:
            m = self.mats.get(name)
            self.assertIsNotNone(m, f'material {name} missing')
            ref = m.get('pbrMetallicRoughness', {}).get('baseColorTexture')
            self.assertIsNotNone(ref, f'{name} has no base colour texture')
            img, info = texture_image(self.doc, self.binary, ref['index'])
            self.assertTrue(info and info[3], f'{name}: base colour {img.get("name")} has no alpha channel')

    def test_build_steps(self) -> None:
        """What the build ran is recorded; every look step that the GLB cannot show by name ran."""
        steps = self.extras.get('build', {}).get('steps', {})
        for mod in MODULES:
            self.assertEqual(steps.get(mod), 'ok', f'module {mod}: {steps.get(mod)}')
        self.assertIn(steps.get('head_texture'), ('baked', 'reused (--no-bake)'))
        for key in ('skin_occlusion_map', 'eye_occlusion_map', 'eye_catchlight'):
            self.assertTrue(steps.get(key), f'build step {key} missing')
        for name in VERTEX_AO:
            self.assertIn(name, steps.get('vertex_ao', ''), f'{name} has no vertex AO')
            mat = self.doc['materials'][self.doc['meshes'][self.mesh_nodes()[name]['mesh']]['primitives'][0]['material']]
            self.assertTrue(mat.get('extras', {}).get('km_vertex_ao'), f'{mat.get("name")} lacks the vertex AO multiply')
            prim = self.doc['meshes'][self.mesh_nodes()[name]['mesh']]['primitives'][0]
            self.assertIn('COLOR_0', prim['attributes'], f'{name} has no COLOR_0 (vertex AO)')

    def test_calibration_recorded(self) -> None:
        """The build records the browser calibration it applied; it must be the one in calibration/ now
        (else the GLB is stale: rebuild after tools/calibrate.py)."""
        cal = self.extras.get('calibration')
        self.assertIsNotNone(cal, 'extras.calibration missing')
        if isinstance(cal, str):
            self.assertTrue(cal.startswith('uncalibrated'), cal)
            return
        for key, path in CALIBRATION.items():
            self.assertIn(key, cal)
            self.assertRegex(cal[key].get('sha256', ''), r'^[0-9a-f]{64}$')
            if path.exists():
                self.assertEqual(cal[key]['sha256'], sha256(path),
                                 f'{path.relative_to(ROOT)} changed since this GLB was built: rebuild')

    def test_root_extras(self) -> None:
        for k in ('photo_origin_world', 'photo_camera', 'subject_gain'):
            self.assertIn(k, self.extras)
        origin = self.extras['photo_origin_world']
        self.assertEqual(len(origin), 3)
        cam = self.extras['photo_camera']
        self.assertAlmostEqual(cam['lens_mm'], 65.0)

    def test_materials(self) -> None:
        names = set(self.mats)
        for n in ('Skin', 'Eye'):
            self.assertIn(n, names)
        for m in self.doc['materials']:
            self.assertNotEqual(m.get('alphaMode'), 'BLEND', f"{m.get('name')} uses alpha blending")
            if m.get('name') in ALPHA_MATERIALS:
                self.assertEqual(m.get('alphaMode'), 'MASK', m.get('name'))
                self.assertTrue(m.get('doubleSided'), m.get('name'))
        # the photo-projected hair shell carries its own (photo) colour: a base colour texture with alpha
        shell = self.mats.get('Hair shell')
        self.assertIsNotNone(shell, 'Hair shell material missing')
        self.assertIn('baseColorTexture', shell.get('pbrMetallicRoughness', {}))

    def test_scale_and_placement(self) -> None:
        """Head top plausible (the eyes are ~1.66 m above the root; glTF Y-up). The shipped GLB
        stores quantized positions (dequantised through the skin), so read the raw export."""
        if not RAW_GLB.exists():
            self.skipTest(f'{RAW_GLB} not present')
        doc, _ = read_glb(RAW_GLB)
        node = next(x for x in doc['nodes'] if x.get('name') == 'KM_Head')
        acc = doc['accessors'][doc['meshes'][node['mesh']]['primitives'][0]['attributes']['POSITION']]
        self.assertGreater(acc['max'][1], 1.68)
        self.assertLess(acc['max'][1], 1.80)

    def test_subject_light(self) -> None:
        """subject_gain = 1 / ENV_E_FRONT (the subject light: a camera-facing surface gets irradiance 1). A wrong
        common.SUBJECT_GAIN would otherwise pass: the raw export and the GLB come from the same build."""
        gain = self.extras.get('subject_gain')
        self.assertEqual(len(gain or []), 3, f'subject_gain {gain!r}')
        for g, e in zip(gain, ENV_E_FRONT):
            self.assertAlmostEqual(g * e, 1.0, delta=0.01, msg=f'subject_gain {gain} vs 1 / ENV_E_FRONT {ENV_E_FRONT}')
        elg = self.extras.get('env_light_gain')
        self.assertTrue(isinstance(elg, list) and len(elg) == 3 and all(x > 0 for x in elg), f'env_light_gain {elg!r}')

    def test_web_contract(self) -> None:
        """The GLB says what a consumer must do (extras.web_contract: KyleCharacter.prepare, the subject light, the
        lashes drawn as coverage) and carries the viewer's alpha cut-offs itself (Hair 0.3: a viewer that skips
        prepare() still cuts the cards where the site does)."""
        wc = self.extras.get('web_contract')
        self.assertIsInstance(wc, dict, 'extras.web_contract missing: nothing in the GLB says it needs KyleCharacter.prepare')
        for key in ('prepare', 'subject_light', 'coverage_materials'):
            self.assertEqual(wc.get(key), WEB_CONTRACT[key], f'web_contract.{key}')
        cut = wc.get('alpha_cutoff') or {}
        self.assertEqual(sorted(cut), sorted(WEB_CONTRACT['alpha_cutoff']), f'web_contract.alpha_cutoff {cut}')
        for name, value in WEB_CONTRACT['alpha_cutoff'].items():
            self.assertAlmostEqual(cut[name], value, places=6)
            m = self.mats.get(name)
            self.assertIsNotNone(m, f'material {name} missing')
            self.assertEqual(m.get('alphaMode'), 'MASK', name)
            self.assertAlmostEqual(m.get('alphaCutoff', 0.5), value, places=5,
                                   msg=f'{name} alphaCutoff {m.get("alphaCutoff", 0.5)} is not the viewer\'s {value}')
        for name in WEB_CONTRACT['coverage_materials']:
            self.assertEqual(self.mats.get(name, {}).get('alphaMode'), 'MASK', f'coverage material {name}')

    def test_eye_material(self) -> None:
        """The eyes' look-critical parts that have no name of their own: the tear film's clear coat and the
        base colour with the painted catchlight (eye_extras.add_catchlight writes *_cl)."""
        eye = self.mats['Eye']
        coat = eye.get('extensions', {}).get('KHR_materials_clearcoat')
        self.assertIsNotNone(coat, 'Eye lost its clear coat (KHR_materials_clearcoat)')
        lo, hi = EYE_CLEARCOAT
        self.assertTrue(lo <= coat.get('clearcoatFactor', 0.0) <= hi, f'Eye clearcoatFactor {coat.get("clearcoatFactor")}')
        img, _ = texture_image(self.doc, self.binary, eye['pbrMetallicRoughness']['baseColorTexture']['index'])
        self.assertTrue(str(img.get('name', '')).endswith('_cl'),
                        f'Eye base colour {img.get("name")!r} is not the catchlight texture (*_cl)')

    def test_build_not_degraded(self) -> None:
        """The build ran strict and no module fell back (common.degraded); a build that ships fallbacks
        (--allow-degraded) says so in its flags."""
        b = self.extras.get('build', {})
        self.assertIn('degraded', b, 'extras.build.degraded missing (built before strict builds?)')
        if '--allow-degraded' not in str(b.get('flags', '')):
            self.assertEqual(list(b['degraded']), [], f'degraded steps shipped: {b["degraded"]}')
            self.assertIs(b.get('strict'), True, 'built without STRICT')

    def test_morph_normal_noise(self) -> None:
        """Morph-target normal deltas below MORPH_NORMAL_EPS are float noise, zeroed by tools/optimize.mjs (they
        were 93 % of the sparse entries, ~360 KB). Sparse accessors are not meshopt-compressed: read them here."""
        checked = 0
        for mesh in self.doc['meshes']:
            for prim in mesh['primitives']:
                for target in prim.get('targets', []):
                    if 'NORMAL' not in target or 'sparse' not in self.doc['accessors'][target['NORMAL']]:
                        continue
                    rows = accessor(self.doc, self.binary, target['NORMAL'])
                    tiny = sum(1 for r in rows if 0.0 < math.hypot(*r) < MORPH_NORMAL_EPS)
                    self.assertEqual(tiny, 0, f'{mesh.get("name")}: {tiny} morph normal deltas below {MORPH_NORMAL_EPS}')
                    checked += 1
        self.assertGreater(checked, 0, 'no sparse morph normal target to check')

    def test_arc_correctives_without_normals(self) -> None:
        """blink_*_mid move the half-closed lid back onto its arc; their normal deltas (the normals of a pose the
        face never takes) tilted the stretched lid band toward the sky mid-blink, a bright flash. tools/optimize.mjs
        zeroes them: an all-zero accessor (no bufferView, no sparse values) or a sparse one whose values are 0."""
        checked = 0
        for mesh in self.doc['meshes']:
            names = mesh.get('extras', {}).get('targetNames', [])
            for prim in mesh['primitives']:
                for i, target in enumerate(prim.get('targets', [])):
                    if i >= len(names) or not names[i].endswith('_mid') or 'NORMAL' not in target:
                        continue
                    acc = self.doc['accessors'][target['NORMAL']]
                    if 'bufferView' in acc or 'extensions' in acc:
                        self.fail(f'{mesh.get("name")} {names[i]}: normal deltas stored (bufferView) - not zeroed')
                    if 'sparse' in acc:
                        rows = accessor(self.doc, self.binary, target['NORMAL'])
                        self.assertFalse(any(math.hypot(*r) > 0 for r in rows), f'{mesh.get("name")} {names[i]}: normal deltas')
                    checked += 1
        self.assertGreater(checked, 0, 'no blink_*_mid normal target found')

    # ------------------------------------------------------------- budgets
    def test_budgets(self) -> None:
        tris = 0
        for node in self.mesh_nodes().values():
            for prim in self.doc['meshes'][node['mesh']]['primitives']:
                if 'indices' in prim:
                    tris += self.doc['accessors'][prim['indices']]['count'] // 3
        self.assertLessEqual(tris, MAX_TRIANGLES)
        self.assertLessEqual(GLB.stat().st_size / 1e6, MAX_FILE_MB)
        self.assertLessEqual(len(self.doc.get('textures', [])), MAX_TEXTURES)


class SourceContractTests(unittest.TestCase):
    """The build modules' cross-module names, read from the source (no Blender, no GLB): every name a module in
    src/ reads from another src module (`import hair as HR` ... `HR.azel`, or `from hair import azel`) is defined
    at that module's top level (def, class, assignment or import, also inside top-level if/try/with blocks).
    A rename would otherwise show only as a degraded step, or an AttributeError, in the next build."""

    @staticmethod
    def top_level_names(tree):
        names = set()

        def visit(body):
            for node in body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    names.add(node.name)
                elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                    for t in (node.targets if isinstance(node, ast.Assign) else [node.target]):
                        names.update(n.id for n in ast.walk(t) if isinstance(n, ast.Name))
                elif isinstance(node, (ast.Import, ast.ImportFrom)):
                    names.update((a.asname or a.name).split('.')[0] for a in node.names)
                elif isinstance(node, (ast.If, ast.Try, ast.With)):
                    visit(node.body)
                    for h in getattr(node, 'handlers', []):
                        visit(h.body)
                    visit(getattr(node, 'orelse', []))
                    visit(getattr(node, 'finalbody', []))
        visit(tree.body)
        return names

    def test_cross_module_names(self) -> None:
        modules = {p.stem: p for p in sorted((ROOT / 'src').glob('*.py'))}
        trees = {m: ast.parse(p.read_text(), str(p)) for m, p in modules.items()}
        defined = {m: self.top_level_names(t) for m, t in trees.items()}
        missing, checked = [], set()
        for m, tree in trees.items():
            aliases = {}
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    aliases.update({a.asname or a.name: a.name for a in node.names if a.name in modules})
                elif isinstance(node, ast.ImportFrom) and node.module in modules and not node.level:
                    for a in node.names:
                        checked.add((node.module, a.name))
                        if a.name != '*' and a.name not in defined[node.module]:
                            missing.append(f'{m}: from {node.module} import {a.name}')
            for node in ast.walk(tree):
                if (isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load)
                        and isinstance(node.value, ast.Name) and node.value.id in aliases):
                    target = aliases[node.value.id]
                    checked.add((target, node.attr))
                    if node.attr not in defined[target]:
                        missing.append(f'{m}: {node.value.id}.{node.attr} ({target}.py has no top-level {node.attr})')
        self.assertGreater(len(checked), 50, 'found almost no cross-module names: is src/ there?')
        self.assertEqual(sorted(set(missing)), [], 'names read from another module that it does not define')


@unittest.skipUnless(RAW_GLB.exists(), f'{RAW_GLB} not present (the raw export of the last build)')
class RawExportTests(unittest.TestCase):
    """Vertex data of the raw export (uncompressed): skin weights and the vertex AO."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.doc, cls.binary = read_glb(RAW_GLB)
        cls.meshes = {n['name']: n for n in cls.doc['nodes'] if 'mesh' in n}

    def prim_rows(self, node_name, semantic):
        node = self.meshes[node_name]
        rows = []
        for prim in self.doc['meshes'][node['mesh']]['primitives']:
            rows += accessor(self.doc, self.binary, prim['attributes'][semantic])
        return rows

    def test_same_build_as_shipped(self) -> None:
        """build/kylemodel.raw.glb and the GLB under test come from the same build (the vertex checks
        below read the raw export): same meshes, triangle counts and root extras."""
        doc, _ = read_glb(GLB)

        def summary(d):
            out = {}
            for n in d['nodes']:
                if 'mesh' in n:
                    out[n['name']] = sum(d['accessors'][p['indices']]['count'] // 3
                                         for p in d['meshes'][n['mesh']]['primitives'] if 'indices' in p)
            return out
        self.assertEqual(summary(doc), summary(self.doc), f'{RAW_GLB.name} is not the export of {GLB.name}: rebuild')
        self.assertEqual(root_extras(doc), root_extras(self.doc))

    def test_skin_weights(self) -> None:
        """Every vertex of every skinned mesh is fully weighted; what rides on the head (hair cards, cap,
        shell, lashes) is weighted to the head and neck only, the eyeballs to their eye bones."""
        for name, node in self.meshes.items():
            skin = self.doc['skins'][node['skin']]
            joints = [self.doc['nodes'][j]['name'] for j in skin['joints']]
            prims = self.doc['meshes'][node['mesh']]['primitives']
            sets = sorted({int(k.split('_')[1]) for p in prims for k in p['attributes'] if k.startswith('JOINTS_')})
            self.assertTrue(sets, f'{name}: no JOINTS_n')
            J = [self.prim_rows(name, f'JOINTS_{s}') for s in sets]
            W = [self.prim_rows(name, f'WEIGHTS_{s}') for s in sets]
            allowed = HEAD_PARTS.get(name)
            bad_sum, bad_bone = 0, {}
            for i in range(len(J[0])):
                total = 0.0
                for js, ws in zip(J, W):
                    for j, w in zip(js[i], ws[i]):
                        if w > 1e-4:
                            total += w
                            bone = joints[int(j)]
                            if allowed is not None and bone not in allowed:
                                bad_bone[bone] = bad_bone.get(bone, 0) + 1
                if abs(total - 1.0) > 0.02:
                    bad_sum += 1
            self.assertEqual(bad_sum, 0, f'{name}: {bad_sum} vertices not fully weighted')
            self.assertFalse(bad_bone, f'{name}: weights on {bad_bone} (allowed {sorted(allowed or [])})')
        for name in HEAD_PARTS:
            self.assertIn(name, self.meshes, f'{name} missing from the raw export')

    def test_morph_targets_decode(self) -> None:
        """accessor() decodes sparse accessors (the morph targets): blink_L moves the left upper lid down."""
        mesh = self.doc['meshes'][self.meshes['KM_Head']['mesh']]
        names = mesh.get('extras', {}).get('targetNames', [])
        index = mesh['primitives'][0]['targets'][names.index('blink_L')]['POSITION']
        rows = accessor(self.doc, self.binary, index)
        moved = [r for r in rows if math.hypot(*r) > 1e-6]
        self.assertGreater(len(moved), 100, f'blink_L moves {len(moved)} vertices')
        sparse = self.doc['accessors'][index].get('sparse')
        if sparse:
            self.assertLessEqual(len(moved), sparse['count'])
        self.assertLess(sum(r[1] for r in moved) / len(moved), 0.0, 'blink_L: the lid moves up (glTF +Y)?')

    def test_vertex_ao(self) -> None:
        """The hoodie and tee carry their baked AO as vertex colours (their fabric textures tile)."""
        for name in VERTEX_AO:
            prims = self.doc['meshes'][self.meshes[name]['mesh']]['primitives']
            self.assertTrue(all('COLOR_0' in p['attributes'] for p in prims), f'{name} has no COLOR_0 (vertex AO)')
            r = [c[0] for c in self.prim_rows(name, 'COLOR_0')]
            self.assertLess(min(r), 0.8, f'{name}: vertex AO never darker than {min(r):.2f}')
            self.assertGreater(max(r) - min(r), 0.2, f'{name}: vertex AO is flat ({min(r):.2f}..{max(r):.2f})')


@unittest.skipUnless(os.environ.get('KM_CLEAN_BOOTSTRAP') == '1',
                     'opt-in: KM_CLEAN_BOOTSTRAP=1 rebuilds from the inputs alone (~1 min, needs Blender)')
class CleanBootstrap(unittest.TestCase):
    """Copy only the build's INPUTS into a new directory (no generated texture, no build/, no previous
    .blend or .glb) and build there: the build must succeed and ship a GLB that passes these tests."""
    INPUTS = ['src', 'tools', 'reference', 'calibration', 'package.json', 'test_kylemodel.py',
              'textures/env_sky_light_equirect.png']

    def test_build_from_inputs_only(self) -> None:
        keep = os.environ.get('KM_BOOTSTRAP_DIR')
        ctx = contextlib.nullcontext(keep) if keep else tempfile.TemporaryDirectory(prefix='km-bootstrap-')
        with ctx as base:
            work = Path(base) / 'kylemodel'
            self.assertFalse(work.exists(), f'{work} already exists')
            work.mkdir(parents=True)
            for item in self.INPUTS:
                src, dst = ROOT / item, work / item
                if src.is_dir():
                    shutil.copytree(src, dst, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
                else:
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)
            (work / 'node_modules').symlink_to((ROOT / 'node_modules').resolve(), target_is_directory=True)
            self.assertEqual(sorted(p.name for p in (work / 'textures').iterdir()), ['env_sky_light_equirect.png'])
            self.assertFalse((work / 'build').exists())
            env = {k: v for k, v in os.environ.items() if not k.startswith('KM_')}
            log_path = work / 'bootstrap_build_log.txt'
            with open(log_path, 'w') as f:
                r = subprocess.run([BLENDER, '-b', '--factory-startup', '--python-exit-code', '1',
                                    '--python', 'src/build_character.py'], cwd=str(work), env=env,
                                   stdout=f, stderr=subprocess.STDOUT, timeout=1200)
            text = log_path.read_text()
            self.assertEqual(r.returncode, 0, f'clean build failed (exit {r.returncode}):\n{text[-5000:]}')
            self.assertIn('BUILD OK', text)
            flagged = [ln for ln in text.splitlines() if '!! ' in ln]       # build failures and module fallbacks
            self.assertFalse(flagged, 'flagged lines in the clean build:\n' + '\n'.join(flagged[:20]))
            for p in ('kylemodel.glb', 'kylemodel.blend', 'build/kylemodel.raw.glb'):
                self.assertTrue((work / p).exists(), f'{p} missing after the clean build')
            # the clean build against the shipped one (information: they differ when the shipped GLB is stale)
            if (ROOT / 'kylemodel.glb').exists():
                a, _ = read_glb(ROOT / 'kylemodel.glb')
                b, _ = read_glb(work / 'kylemodel.glb')

                def tris(d):
                    return {n['name']: sum(d['accessors'][p['indices']]['count'] // 3 for p in d['meshes'][n['mesh']]['primitives'])
                            for n in d['nodes'] if 'mesh' in n}
                diff = {k: (tris(a).get(k), tris(b).get(k)) for k in set(tris(a)) | set(tris(b)) if tris(a).get(k) != tris(b).get(k)}
                print(f'\n[bootstrap] clean build vs shipped kylemodel.glb triangle counts: {diff or "identical"}')
                # the same sources, inputs, flags and calibration must give the same bytes (a warm build may not
                # depend on what an earlier build left in textures/ or build/)
                ra, rb = root_extras(a), root_extras(b)
                keys = ('sources', 'inputs', 'flags', 'blender')
                same = (all(json.dumps(ra.get('build', {}).get(k), sort_keys=True) == json.dumps(rb.get('build', {}).get(k), sort_keys=True)
                            for k in keys) and ra.get('build', {}).get('sources') is not None
                        and json.dumps(ra.get('calibration'), sort_keys=True) == json.dumps(rb.get('calibration'), sort_keys=True))
                sa, sb = sha256(ROOT / 'kylemodel.glb'), sha256(work / 'kylemodel.glb')
                print(f'[bootstrap] shipped {sa[:12]} vs clean {sb[:12]}: '
                      + ('identical' if sa == sb else 'different') + ('' if same else ' (the shipped GLB records other sources/inputs: not compared)'))
                if same:
                    self.assertEqual(sa, sb, 'same sources, inputs, flags and calibration, but the clean build differs from the '
                                             'shipped kylemodel.glb: the build depends on left-overs of an earlier one')


if __name__ == '__main__':
    unittest.main()
