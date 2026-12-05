"""Stage A, step 1b: the turntable groom grown on the website's UNREFINED head.

Same as build_turntable.prepare_character(hair='strands') minus refine.apply and minus the Cycles look (only the
groom geometry and its per-strand data matter here): the shipped character is appended from kylemodel/kylemodel.blend,
groom.build runs with every constant and rule unchanged (EYE_CLEAR, drape, collide with KM_Head and the hood, ...).

  Blender -b --factory-startup --python-exit-code 1 --python kylemodel/tools/webhair/build_webhair.py -- \
      [--out turntable/build/webhair/blend/webhair-groom.blend (default)] [--roots 85000]

Writes the scratch .blend (the website's character + KM_HairStrands; the cards / cap / shell are kept for checks) and
an npz beside it with the strands (N, NP, 3, character frame, m), the per-strand tone and the build stats.
"""
import sys
import time
from pathlib import Path

import bpy
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tt  # noqa: E402
import groom  # noqa: E402

WEBHAIR = tt.BUILD / 'webhair'     # scratch output (git-ignored): turntable/build/webhair


def main():
    a = tt.argv()
    opt = lambda k, d=None: (a[a.index(k) + 1] if k in a else d)
    out = Path(opt('--out', WEBHAIR / 'blend' / 'webhair-groom.blend'))
    roots = int(opt('--roots', 0)) or None
    t0 = time.time()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    col = tt.append_character()
    bpy.context.view_layer.update()
    ob = groom.build(col, **({'n_roots': roots} if roots else {}))
    cu = ob.data
    n = len(cu.points)
    P = np.zeros(n * 3, np.float32)
    cu.points.foreach_get('position', P)
    N = len(cu.curves)
    P = P.reshape(N, groom.NP, 3)
    tone = np.zeros(N, np.float32)
    cu.attributes['tone'].data.foreach_get('value', tone)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out.with_suffix('.npz'), P=P, tone=tone, NP=groom.NP, radius=np.array(groom.RADIUS),
                        stats=str(groom.build.stats))
    bpy.ops.wm.save_as_mainfile(filepath=str(out), compress=True)
    tt.log(f'saved {out} + {out.with_suffix(".npz").name} ({time.time() - t0:.1f} s)')


if __name__ == '__main__':
    main()
