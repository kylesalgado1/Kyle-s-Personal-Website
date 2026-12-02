"""Validate the exported scene without Blender or third-party dependencies."""
import json
import math
import struct
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent

class EnvironmentTests(unittest.TestCase):
    document: dict[str, Any]
    binary: bytes

    @classmethod
    def setUpClass(cls) -> None:
        raw = (ROOT / 'sunset-environment.glb').read_bytes()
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

    def test_embedded_resources(self) -> None:
        self.assertTrue(self.document.get('images'))
        for image in self.document['images']:
            self.assertIn('bufferView', image)
        for buffer in self.document['buffers']:
            self.assertNotIn('uri', buffer)

    def test_buffer_bounds(self) -> None:
        for view in self.document['bufferViews']:
            offset = view.get('byteOffset', 0)
            self.assertGreaterEqual(offset, 0)
            self.assertGreater(view['byteLength'], 0)
            self.assertLessEqual(offset + view['byteLength'], len(self.binary))

    def test_geometry_bounds(self) -> None:
        for mesh in self.document['meshes']:
            for primitive in mesh['primitives']:
                accessor = self.document['accessors'][primitive['attributes']['POSITION']]
                self.assertGreater(accessor['count'], 0)
                for lo, hi in zip(accessor['min'], accessor['max']):
                    self.assertTrue(math.isfinite(lo) and math.isfinite(hi))
                    self.assertLessEqual(lo, hi)

    def test_environment_and_motion(self) -> None:
        names = {node.get('name', '') for node in self.document['nodes']}
        self.assertIn('Rolling golden hills', names)
        self.assertIn('Lavender sunset sky dome', names)
        self.assertIn('Winding neighborhood road', names)
        self.assertGreater(len(self.document.get('animations', [])), 0)
        self.assertGreater(len(self.document.get('cameras', [])), 0)
        self.assertGreater((ROOT / 'sunset-environment.blend').stat().st_size, 0)

if __name__ == '__main__':
    unittest.main()
