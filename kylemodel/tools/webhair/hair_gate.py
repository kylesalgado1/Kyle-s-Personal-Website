"""Does the strand hair cover what the photo's hair covers? (the outline alone cannot tell: skin fills the gaps)

    $BLENDER -b scenes/kyle-turntable.blend --python kylemodel/tools/webhair/hair_gate.py -- <outdir> [--samples 24]

Renders the hair alone through the photo's camera (everything else holds out, so the head hides what it hides) and
compares the matte with reference/masks/hair.png. Writes hair_matte.png and hair_gate.png (the photo; blue = the
photo's hair with no strands over it, red = strands where the photo has none) and prints the counts by zone.
"""
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tt  # noqa: E402

sys.path.insert(0, str(tt.KM / 'src'))
import common as C  # noqa: E402


def main(out, samples=24):
    import OpenImageIO as oiio
    out.mkdir(parents=True, exist_ok=True)
    sc = bpy.context.scene
    tt.enable_gpu(sc)
    sc.frame_set(1)
    for o in sc.objects:
        if o.type in ('MESH', 'CURVES'):
            o.is_holdout = o.type != 'CURVES'
        if o.name in ('KM_Hair', 'KM_HairCap', 'KM_HairShell'):     # webhair copy: the variant blend keeps the web hair
            o.hide_render = True
    cam = C.photo_camera()
    root = bpy.data.objects.get('Kyle root')
    if root is not None:                       # the character may stand off the origin: the camera goes with him
        cam.location = (cam.location[0] + root.location[0] - tt.HEAD_AXIS[0],
                        cam.location[1] + root.location[1] - tt.HEAD_AXIS[1], cam.location[2] + root.location[2])
    sc.camera = cam
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = C.IMG_W, C.IMG_H, 100
    sc.render.film_transparent = True
    sc.render.image_settings.file_format = 'PNG'
    sc.render.image_settings.color_mode = 'RGBA'
    sc.cycles.samples = samples
    sc.cycles.use_denoising = False
    sc.render.filepath = str(out / 'hair_matte.png')
    bpy.ops.render.render(write_still=True)
    a = oiio.ImageBuf(str(out / 'hair_matte.png')).get_pixels(oiio.FLOAT)[..., 3]
    read = lambda p: oiio.ImageBuf(str(p)).get_pixels(oiio.FLOAT)
    hair = read(tt.KM / 'reference' / 'masks' / 'hair.png')[..., 0] > 0.5
    person = read(tt.KM / 'reference' / 'masks' / 'person.png')[..., 0] > 0.5
    photo = read(tt.KM / 'reference' / 'kyle-reference.png')[..., :3]
    L = C.landmarks()
    eye_v = float(np.mean([L['eyes'][k]['center'][1] for k in L['eyes']])) if 'eyes' in L else 660.0
    vv, uu = np.mgrid[0:a.shape[0], 0:a.shape[1]]
    missing = hair & (a < 0.5)
    extra = (~hair) & person & (a > 0.5)
    fringe = (vv > eye_v - 150) & (vv < eye_v + 40) & (np.abs(uu - 580) < 190)
    print(f'[hair gate] photo hair {int(hair.sum())} px; no strands over it: {int(missing.sum())} px '
          f'({int((missing & fringe).sum())} in the fringe zone); strands over the photo\'s skin/clothes: '
          f'{int(extra.sum())} px ({int((extra & fringe).sum())} in the fringe zone)', flush=True)
    cov = a > 0.5
    inter, union = int((cov & hair).sum()), int((cov | hair).sum())
    print(f'[hair gate] IoU {inter / max(union, 1):.4f}; strand px {int(cov.sum())}; extra anywhere {int((cov & ~hair).sum())} '
          f'(outside the person {int((cov & ~person).sum())}); missing {int(missing.sum())}', flush=True)
    np.save(out / 'hair_matte_alpha.npy', a.astype(np.float32))
    o = photo * 0.55 + 0.25
    o[missing] = (0.1, 0.3, 1.0)
    o[extra] = (1.0, 0.15, 0.1)
    ob = oiio.ImageBuf(oiio.ImageSpec(o.shape[1], o.shape[0], 3, oiio.UINT8))
    ob.set_pixels(oiio.ROI(0, o.shape[1], 0, o.shape[0]), np.clip(o, 0, 1).astype(np.float32))
    ob.write(str(out / 'hair_gate.png'))


if __name__ == '__main__':
    a = tt.argv()
    main(Path(a[0]).resolve(), int(a[a.index('--samples') + 1]) if '--samples' in a else 24)
