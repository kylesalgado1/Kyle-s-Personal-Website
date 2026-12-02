"""Rebuild the merged wind chunks after editing individual plants.

    <blender> sunset-environment.blend --python src/rebuild_vegetation.py            (UI: run, then save)
    <blender> -b sunset-environment.blend --python src/rebuild_vegetation.py -- --save

Workflow: enable the excluded "Editable instances" collection, move / duplicate /
delete trees, shrubs or ground cover in "Tree instances" and "Cover instances"
(new copies keep their custom properties), then run this script. It deletes the
old chunks in "Vegetation" and "Ground cover" and rebuilds them with the same
phase-shifted wind shape keys, so the glTF export picks the edits up.
"""
from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

import bpy  # noqa: E402

import build_scene as B  # noqa: E402
import wind as W  # noqa: E402


def main():
    cols = {name: bpy.data.collections[name] for name in ('Vegetation', 'Ground cover')}
    for col in cols.values():
        for o in list(col.objects):
            me = o.data
            bpy.data.objects.remove(o)
            if me is not None and me.users == 0:
                bpy.data.meshes.remove(me)
    W.clear_cache()
    trees = [o for o in bpy.data.collections['Tree instances'].objects if o.type == 'MESH']
    cover = [o for o in bpy.data.collections['Cover instances'].objects if o.type == 'MESH']
    for o in trees:
        if 'category' not in o:
            o['category'] = 'tree'
    for o in cover:
        o['category'] = 'grass'
    chunks = B.chunk_vegetation(trees, cover, cols)
    print(f'rebuilt {len(chunks)} chunks from {len(trees)} plants and {len(cover)} ground-cover pieces')
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    if '--save' in argv:
        bpy.context.preferences.filepaths.save_version = 0
        bpy.ops.wm.save_mainfile()


if __name__ == '__main__':
    main()
