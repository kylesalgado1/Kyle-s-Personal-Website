"""Compare a photo-match render with the reference photo.

    <blender-python> tools/compare.py render.png ref.png out_side_by_side.png

Writes a side-by-side image (photo | render, same height, measurement boxes drawn
in cyan) and prints:

* the skyline row in both images at columns either side of the person,
* mean sRGB per material, measured in a box of that material in each image.

Coordinates are reference-photo pixels (1086 x 1448); the render is resized to
that. Each material has its own photo box and render box, because the two
layouts are not identical below the skyline (v2 measured one shared box per
region and partly sampled sky, the person's hoodie and tree trunks). Render
boxes are valid for the v3 layout; re-check them by eye on the side-by-side
after layout changes. The person in the photo is never sampled.
"""
import sys

import numpy as np
import OpenImageIO as oiio

REF_W, REF_H = 1086, 1448
# material: (photo box, render box or None = same box)
BOXES = {
    'sky top':      ((0, 0, 1086, 150), None),
    'sky low':      ((0, 300, 1086, 440), None),
    'hill face L':  ((170, 500, 330, 545), None),
    'hill face R':  ((790, 568, 900, 596), None),
    'trees':        ((95, 690, 320, 775), (60, 765, 200, 855)),
    'stucco wall':  ((205, 852, 285, 905), (8, 805, 45, 860)),
    'dry field':    ((840, 885, 1010, 955), (840, 890, 990, 955)),
    'road':         ((0, 990, 280, 1040), (420, 985, 800, 1020)),
    'lot left':     ((0, 1075, 60, 1170), (300, 1090, 600, 1180)),
    'lot right':    ((1012, 1090, 1086, 1290), (430, 1290, 600, 1440)),
}
SKYLINE_COLS = [0, 40, 80, 120, 160, 200, 240, 280, 320, 820, 860, 900, 940, 980]   # 1000+ hits the street light
PERSON = (330, 455, 800, REF_H)   # x0, y0, x1, y1: darkened in the side-by-side, never sampled


def load(path):
    buf = oiio.ImageBuf(path)
    a = np.asarray(buf.get_pixels(oiio.FLOAT))[..., :3]
    if a.shape[:2] != (REF_H, REF_W):
        src = oiio.ImageBuf(oiio.ImageSpec(a.shape[1], a.shape[0], 3, oiio.FLOAT))
        src.set_pixels(oiio.ROI(), np.ascontiguousarray(a, np.float32))
        a = np.asarray(oiio.ImageBufAlgo.resize(src, roi=oiio.ROI(0, REF_W, 0, REF_H, 0, 1, 0, 3)).get_pixels(oiio.FLOAT))[..., :3]
    return a


def skyline(a):
    """First row (from 420 down) where the bright pink sky gives way to land."""
    rows = []
    for c in SKYLINE_COLS:
        r = a[420:700, max(c - 2, 0):c + 3, 0].mean(1) * 255
        idx = np.where((r < 150) & (np.r_[r[3:], [0, 0, 0]] < 150))[0]
        rows.append(420 + int(idx[0]) if len(idx) else -1)
    return rows


def box_stats(a, b):
    x0, y0, x1, y1 = b
    p = a[y0:y1, x0:x1].reshape(-1, 3) * 255
    return p.mean(0), p.mean(1).std()


def draw(a, b, col=(0.0, 1.0, 1.0)):
    x0, y0, x1, y1 = b
    a[y0:y0 + 2, x0:x1] = col; a[y1 - 2:y1, x0:x1] = col
    a[y0:y1, x0:x0 + 2] = col; a[y0:y1, x1 - 2:x1] = col


def main(render_path, ref_path, out_path):
    ren = load(render_path); ref = load(ref_path)
    sp, sr = skyline(ref), skyline(ren)
    print('skyline column  ', SKYLINE_COLS)
    print('skyline photo   ', sp)
    print('skyline render  ', sr)
    print('skyline diff px ', [b - a for a, b in zip(sp, sr)])
    print(f'\n{"material":12s} {"photo sRGB":>16s} {"render sRGB":>16s}  diff         | value std photo/render')
    ref_v, ren_v = ref.copy(), ren.copy()
    for name, (pb, rb) in BOXES.items():
        rb = rb or pb
        (pm, ps), (rm, rs) = box_stats(ref, pb), box_stats(ren, rb)
        print(f'{name:12s} {str(np.round(pm).astype(int)):>16s} {str(np.round(rm).astype(int)):>16s}  '
              f'{str(np.round(rm - pm).astype(int)):12s} | {ps:5.1f} {rs:5.1f}')
        draw(ref_v, pb); draw(ren_v, rb)
    x0, y0, x1, y1 = PERSON
    ref_v[y0:y1, x0:x1] *= 0.3   # shade the person so the eye skips it
    combo = np.concatenate([ref_v, np.ones((REF_H, 12, 3), np.float32), ren_v], 1)
    out = oiio.ImageBuf(oiio.ImageSpec(combo.shape[1], combo.shape[0], 3, oiio.UINT8))
    out.set_pixels(oiio.ROI(), (np.clip(combo, 0, 1) * 255 + 0.5).astype(np.uint8))
    out.write(out_path)
    print('wrote', out_path)


if __name__ == '__main__':
    main(*sys.argv[1:4])
