"""Validate the exported web scene without Blender or third-party dependencies.

    python3 -m unittest test_environment.py

The GLB is meshopt-compressed (EXT_meshopt_compression): compressed bytes live
in the single BIN chunk, and each compressed bufferView also points at a
"fallback" buffer that has no data of its own. Those fallback views are
checked against the extension's compressed range instead of the BIN chunk.
"""
import json
import math
import struct
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
GLB = ROOT / 'sunset-environment.glb'
BLEND = ROOT / 'sunset-environment.blend'

# Web budgets (desktop-first hero scene; see README "Performance").
MAX_TRIANGLES = 1_400_000
MAX_FILE_MB = 40
MAX_TEXTURES = 32


class EnvironmentTests(unittest.TestCase):
    document: dict[str, Any]
    binary: bytes

    @classmethod
    def setUpClass(cls) -> None:
        raw = GLB.read_bytes()
        magic, version, length = struct.unpack_from('<4sII', raw)
        if magic != b'glTF' or version != 2 or length != len(raw):
            raise ValueError('Invalid GLB header')
        size, kind = struct.unpack_from('<I4s', raw, 12)
        if kind != b'JSON':
            raise ValueError('Missing GLB JSON chunk')
        cls.document = json.loads(raw[20:20 + size])
        offset = 20 + size
        binary_size, binary_kind = struct.unpack_from('<I4s', raw, offset)
        if binary_kind != b'BIN\x00' or offset + 8 + binary_size != len(raw):
            raise ValueError('Invalid GLB binary chunk')
        cls.binary = raw[offset + 8:]

    # ------------------------------------------------------------- container
    def test_embedded_resources(self) -> None:
        self.assertTrue(self.document.get('images'))
        for image in self.document['images']:
            self.assertIn('bufferView', image)
        for buffer in self.document['buffers']:
            self.assertNotIn('uri', buffer)

    def test_buffer_bounds(self) -> None:
        buffers = self.document['buffers']
        for view in self.document['bufferViews']:
            self.assertGreater(view['byteLength'], 0)
            meshopt = view.get('extensions', {}).get('EXT_meshopt_compression')
            if meshopt is not None:
                # compressed data must lie inside the BIN chunk
                c_off = meshopt.get('byteOffset', 0)
                self.assertEqual(meshopt['buffer'], 0)
                self.assertLessEqual(c_off + meshopt['byteLength'], len(self.binary))
                fallback = buffers[view['buffer']]
                if view['buffer'] != 0:
                    self.assertTrue(fallback.get('extensions', {}).get('EXT_meshopt_compression', {}).get('fallback'))
                continue
            self.assertEqual(view['buffer'], 0)
            offset = view.get('byteOffset', 0)
            self.assertGreaterEqual(offset, 0)
            self.assertLessEqual(offset + view['byteLength'], len(self.binary))

    def test_geometry_bounds(self) -> None:
        for mesh in self.document['meshes']:
            for primitive in mesh['primitives']:
                accessor = self.document['accessors'][primitive['attributes']['POSITION']]
                self.assertGreater(accessor['count'], 0)
                for lo, hi in zip(accessor['min'], accessor['max']):
                    self.assertTrue(math.isfinite(lo) and math.isfinite(hi))
                    self.assertLessEqual(lo, hi)

    # ----------------------------------------------------------------- scene
    def test_environment_and_motion(self) -> None:
        names = {node.get('name', '') for node in self.document['nodes']}
        self.assertIn('Rolling golden hills', names)
        self.assertIn('Lavender sunset sky dome', names)
        self.assertIn('Winding neighborhood road', names)
        self.assertGreater(len(self.document.get('animations', [])), 0)
        self.assertGreater(len(self.document.get('cameras', [])), 0)
        self.assertGreater(BLEND.stat().st_size, 0)

    def test_wind_is_morph_target_animation(self) -> None:
        animated = set()
        for anim in self.document['animations']:
            for ch in anim['channels']:
                self.assertEqual(ch['target']['path'], 'weights')
                animated.add(ch['target']['node'])
        self.assertGreater(len(animated), 0)
        for node_index in animated:
            mesh = self.document['meshes'][self.document['nodes'][node_index]['mesh']]
            for prim in mesh['primitives']:
                # sway sin/cos (+ flutter sin/cos on near chunks)
                self.assertIn(len(prim.get('targets', [])), (2, 4))

    def test_materials(self) -> None:
        mats = {m['name']: m for m in self.document['materials']}
        sky = next(m for n, m in mats.items() if 'sky' in n.lower())
        self.assertIn('KHR_materials_unlit', sky.get('extensions', {}))
        masked = [m for m in mats.values() if m.get('alphaMode') == 'MASK']
        self.assertTrue(masked, 'foliage / ground cover should use alpha MASK')
        for m in masked:
            self.assertTrue(m.get('doubleSided'))
        self.assertFalse([m for m in mats.values() if m.get('alphaMode') == 'BLEND'],
                         'no alpha-blended materials (sorting cost, artifacts)')

    def test_web_budgets(self) -> None:
        tris = 0
        for mesh in self.document['meshes']:
            for prim in mesh['primitives']:
                if 'indices' in prim:
                    tris += self.document['accessors'][prim['indices']]['count'] // 3
                else:
                    tris += self.document['accessors'][prim['attributes']['POSITION']]['count'] // 3
        self.assertLess(tris, MAX_TRIANGLES)
        self.assertLess(GLB.stat().st_size / 1e6, MAX_FILE_MB)
        self.assertLessEqual(len(self.document.get('textures', [])), MAX_TEXTURES)
        used = set(self.document.get('extensionsUsed', []))
        self.assertIn('EXT_meshopt_compression', used)
        required = set(self.document.get('extensionsRequired', []))
        self.assertTrue(required <= {'EXT_meshopt_compression', 'KHR_mesh_quantization', 'EXT_texture_webp'})


if __name__ == '__main__':
    unittest.main()
