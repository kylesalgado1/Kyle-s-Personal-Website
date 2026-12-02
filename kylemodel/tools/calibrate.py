"""Closed-loop colour calibration: browser capture vs the photo, at the photo framing.

    $BLENDER_PY tools/calibrate.py previews/<capture>.png [--reset] [--skin-only] [--with-hair] [--with-tee]
                                   [--glb kylemodel.glb] [--force]
    (npm run calibrate -- previews/<capture>.png [flags])

The viewer's light probe (three.js PMREM) is not exactly the spherical-harmonics irradiance
the skin bake divides by, so the web render drifts a few levels from the photo. This tool
measures the drift and stores corrections that the build applies:
* calibration/skin_correction.npz  - a smooth per-pixel ratio map in photo space (linear light) over
  the skin, plus its median for unseen skin; face_texture.bake multiplies the albedo by it.
* calibration/material_gains.json  - per-material linear gains (Hair, Hair cap, Hoodie fleece, Tee) from
  masked region means; build_character applies them together with the env -> subject conversion.
Corrections accumulate: run capture -> calibrate -> rebuild, 1-2 times.

The capture must show the GLB (--glb, default kylemodel.glb) built with the calibration/ files as they are now:
the build records their sha256 in the GLB extras 'calibration'. Before writing anything this tool checks that
record and EXITS 1 when it does not match (the correction would be applied on the wrong base, or twice): a GLB
built with other calibration files, an --uncalibrated GLB without --reset, a calibrated GLB with --reset, or a
GLB that records nothing. --force calibrates anyway. To start over: build with --uncalibrated, capture, then
calibrate with --reset. Exit codes: 0 written, 1 refused (nothing written), 2 usage (no capture given).

calibration/ holds rebuild INPUTS (the build fails without them unless --uncalibrated): keep them with
the sources, not in build/.
"""
import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import common as C  # noqa: E402

GAIN_CLAMP = (0.35, 1.8)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def glb_calibration(path=C.ROOT / 'kylemodel.glb'):
    """The 'calibration' extras of a GLB (None when it has none or is missing)."""
    try:
        raw = Path(path).read_bytes()
        n = struct.unpack_from('<I', raw, 12)[0]
        doc = json.loads(raw[20:20 + n])
    except (OSError, ValueError, struct.error):
        return None
    for scene in doc.get('scenes', []):
        if 'calibration' in scene.get('extras', {}):
            return scene['extras']['calibration']
    return None


def capture_build_problems(reset, glb=C.ROOT / 'kylemodel.glb'):
    """Why the capture cannot be of a build with the current calibration (the corrections would be applied
    twice, or on the wrong base): a list of messages, empty when the GLB's record matches calibration/."""
    cal = glb_calibration(glb)
    if cal is None:
        return [f'{glb} records no calibration (missing, or built before the build recorded it): rebuild, capture, '
                f'then calibrate']
    if reset:
        if not (isinstance(cal, str) and cal.startswith('uncalibrated')):
            return [f'--reset discards the current corrections, but {Path(glb).name} was built WITH calibration: the '
                    f'capture must show an --uncalibrated build (npm run build -- --uncalibrated, capture, calibrate --reset)']
        return []
    if isinstance(cal, str):
        return [f'{Path(glb).name} was built --uncalibrated: use --reset (accumulating onto calibration/ would apply the '
                f'old corrections twice)']
    out = []
    for key, p in (('skin_correction', C.SKIN_CORRECTION), ('material_gains', C.MATERIAL_GAINS)):
        rec = cal.get(key, {}).get('sha256') if isinstance(cal.get(key), dict) else None
        if p.exists() and rec != sha256(p):
            out.append(f'{Path(glb).name} was built with another {p.name} ({str(rec)[:12]}) than calibration/ holds now '
                       f'({sha256(p)[:12]}): rebuild and capture again before calibrating')
        elif not p.exists() and rec is not None:
            out.append(f'{Path(glb).name} was built with {p.name} ({str(rec)[:12]}), which calibration/ no longer has')
    return out


def erode(m, n):
    for _ in range(n):
        e = m.copy()
        e[1:] &= m[:-1]; e[:-1] &= m[1:]; e[:, 1:] &= m[:, :-1]; e[:, :-1] &= m[:, 1:]
        m = e
    return m


def parse_args(argv=None):
    ap = argparse.ArgumentParser(prog='calibrate.py', description='Browser capture vs the photo: update calibration/.')
    ap.add_argument('capture', help='a browser capture at the photo framing (web/?capture=<name> -> previews/<name>.png)')
    ap.add_argument('--reset', action='store_true', help='start over (the capture must show an --uncalibrated build)')
    ap.add_argument('--skin-only', action='store_true', help='update calibration/skin_correction.npz only')
    ap.add_argument('--with-hair', action='store_true', help='also fit the Hair / Hair cap gain (left at 1 by default)')
    ap.add_argument('--with-tee', action='store_true', help='also fit the Tee gain (left at 1 by default)')
    ap.add_argument('--glb', default=str(C.ROOT / 'kylemodel.glb'), help='the GLB the capture shows (default kylemodel.glb)')
    ap.add_argument('--force', action='store_true', help='calibrate although the GLB\'s calibration record does not match')
    return ap.parse_args(argv)


def main():
    a = parse_args()
    reset = a.reset
    problems = capture_build_problems(reset, Path(a.glb))
    for msg in problems:
        print(('WARNING (--force): ' if a.force else 'ERROR: ') + msg)
    if problems and not a.force:
        print('nothing written (--force to calibrate anyway)')
        sys.exit(1)
    if not Path(a.capture).exists():
        print(f'ERROR: {a.capture} does not exist; nothing written')
        sys.exit(1)
    cap = C.read_image(a.capture)[..., :3]
    photo = C.photo()
    # the lips are deliberately a little thinner than the photo's (the user's request, 2026-11-28): compare the
    # capture with the photo as the skin texture reproduces it around the mouth (the same thinning), or the lip
    # border's colour change would read as a skin error and be painted back as a ghost of the old border
    # The same for the eyes, a little more open than the photo's (round 5): the photo as the skin texture reproduces it
    # (face_texture.feature_image: thinned lips, opened lids), or the opened lid's lash line would read as skin error
    import face_texture  # noqa: E402
    if hasattr(face_texture, 'feature_image'):
        photo = face_texture.feature_image(photo, C.landmarks())
    elif hasattr(face_texture, 'lip_thin_image'):
        photo = face_texture.lip_thin_image(photo, C.landmarks())
    if cap.shape != photo.shape:
        print(f'ERROR: capture {cap.shape[1]}x{cap.shape[0]} is not the photo framing {photo.shape[1]}x{photo.shape[0]} '
              f'(web/?capture=<name>); nothing written')
        sys.exit(1)
    pl, cl = C.srgb_to_linear(photo), C.srgb_to_linear(cap)
    skin = erode(C.read_mask('skin') > 0.5, 3)
    # leave the eyes, nostrils and lip line out (shapes, not albedo)
    L = C.landmarks()
    from head import point_in_poly  # noqa: E402
    H, W = skin.shape
    Y, X = np.mgrid[0:H, 0:W] + 0.5
    import head_shape  # noqa: E402
    for Le in (L, head_shape.opened_eyes(L) if hasattr(head_shape, 'opened_eyes') else L):   # traced and opened
        for e in ('eye_L', 'eye_R'):
            poly = np.array(Le[e]['upper'] + Le[e]['lower'][::-1], float)
            inside = point_in_poly(X, Y, poly)
            skin &= erode(~inside, 3)               # not within 3 px of the eye opening
    for k in ('nostril_L', 'nostril_R'):
        cx, cy = L['nose'][k]
        skin &= ((X - cx) / 12) ** 2 + ((Y - cy) / 9) ** 2 > 1
    # smooth ratio over the skin (normalised convolution)
    sig = 9.0
    w = skin.astype(float)
    num = C.gaussian_blur(pl * w[..., None], sig)
    den = C.gaussian_blur(cl * w[..., None], sig)
    ws = C.gaussian_blur(w, sig)
    ok = ws > 0.25
    ratio = np.ones_like(pl)
    ratio[ok] = (num[ok] + 1e-5) / (den[ok] + 1e-5)
    ratio = np.clip(ratio, *GAIN_CLAMP)
    med = np.median(ratio[skin], 0)
    ratio[~ok] = med
    C.CALIB_DIR.mkdir(parents=True, exist_ok=True)
    out = C.SKIN_CORRECTION
    if out.exists() and not reset:
        prev = np.load(out)
        ratio = np.clip(ratio * prev['ratio'], *GAIN_CLAMP)
        med = med * prev['median']
    np.savez_compressed(out, ratio=ratio.astype(np.float32), median=med.astype(np.float32))
    print(f'skin: median ratio (linear) {np.round(np.median(np.load(out)["ratio"][skin], 0), 3)} -> {out} '
          f'(sha256 {sha256(out)[:12]})')

    if a.skin_only:
        print('rebuild to apply (the GLB extras record the sha256 of calibration/)')
        return
    gains_path = C.MATERIAL_GAINS
    gains = {} if (reset or not gains_path.exists()) else json.loads(gains_path.read_text())
    regions = {'Hoodie fleece': erode(C.read_mask('hoodie') > 0.5, 6)}
    # the tee's look is its sheen and the hood's shadow, not its albedo: a gain overshoots (left at 1 unless asked)
    if a.with_tee:
        regions['Tee'] = erode(C.read_mask('tee') > 0.5, 2)
    gains.setdefault('Tee', [1.0, 1.0, 1.0])
    # hair.py fits its tone ramp per photo band on three.js captures at gain 1, so the hair is
    # left alone unless asked (a top-of-head gain would also shift the bands below it)
    if a.with_hair:
        regions['Hair'] = erode(C.read_mask('hair') > 0.5, 4) & (Y < 640)
    gains.setdefault('Hair', [1.0, 1.0, 1.0])
    gains.setdefault('Hair cap', [1.0, 1.0, 1.0])
    # the fleece gain is measured on the hoodie's body only: below the hood (hoodie.py darkens the hood from
    # the photo's own shading through an occlusion map; a gain fitted over it would undo that), and without
    # the grommets, cords and aglets (grommet -> cord centreline -> aglet, as traced in hoodie.py)
    import hoodie as HD  # noqa: E402
    regions['Hoodie fleece'] &= Y > 1130
    for side in ('R', 'L'):
        gx, gy = L['hoodie'][f'grommet_{side}']
        regions['Hoodie fleece'] &= np.hypot(X - gx, Y - gy) > 15
        pts = np.array([(gx, gy)] + list(HD.CORD_PX[side]) + list(HD.AGLET_PX[side]), float)
        for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
            t = np.clip(((X - x0) * (x1 - x0) + (Y - y0) * (y1 - y0)) / max((x1 - x0) ** 2 + (y1 - y0) ** 2, 1e-9), 0, 1)
            d = np.hypot(X - (x0 + t * (x1 - x0)), Y - (y0 + t * (y1 - y0)))
            regions['Hoodie fleece'] &= d > 14
    for name, m in regions.items():
        if m.sum() < 50:
            continue
        g = np.clip(pl[m].mean(0) / np.maximum(cl[m].mean(0), 1e-5), *GAIN_CLAMP)
        prev = np.array(gains.get(name, [1, 1, 1]), float)
        gains[name] = [float(v) for v in np.clip(prev * g, 0.3, 3.0)]
        if name == 'Hair':
            gains['Hair cap'] = gains[name]
        print(f'{name:14s} photo {np.round(C.linear_to_srgb(pl[m].mean(0)) * 255).astype(int)} '
              f'web {np.round(C.linear_to_srgb(cl[m].mean(0)) * 255).astype(int)}  gain now {np.round(gains[name], 3)}')
    gains_path.write_text(json.dumps(gains, indent=2))
    print('->', gains_path, f'(sha256 {sha256(gains_path)[:12]}); rebuild to apply (the GLB extras record the sha256 of '
          'calibration/)')


if __name__ == '__main__':
    main()
