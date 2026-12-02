"""Eye details added at assembly (they need the finished head's lids):

* eye_occlusion(hb): occlusion texture on the eyes' polar UVs from the real lid outlines - three.js
  applies it to the IBL diffuse, specular and clear coat (no bright ring of sky reflection) - and each eye's own,
  darker and warmer share of it (plus the sclera's per-eye gain) as a vertex colour (eyes.SHADE_ATTR).
* add_catchlight(mat): the photo's catchlight dot painted on the iris texture.

Called by build_character.py (moved out of it so the eye look can be worked on on its own).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402


# Round 2 (no lens): the lash cards hang over the top of the opening and the outer white and now carry part of the
# photo's darkness there themselves, so the painted lid shadow is lighter than in round 1 (0.72 / 0.30, 0.48, 0.88:
# together with the cards the top of the opening was a near-black 3-4 px band and the outer white L10-30 where
# the photo reads L30-70)
# Round 4: the clump lashes now cover the top of the opening and the outer white themselves, as dense as the photo's
# lash band (build/lash5b: T profiles below the traced lid); with the outer-corner shadow at its round-3 strength (0.50)
# the outer whites below the band read 20-35 levels under the photo's (columns through them: photo L95-109, render
# L64-85) and the eyes box went 3-4 levels dark. The shadow under the band (OCC_UPPER) stays: the lashes hang over a
# shaded eyeball in the photo (at 0.15 the band read 7-13 levels light at 1.5-3 mm below the lid)
OCC_EDGE = (0.55, 0.25)   # contact shadow along the lid edge: depth, less this much at the inner corner
OCC_UPPER = 0.30          # shadow of the upper lid and lashes over the top ~3 mm (6 px) of the eye (round 3: 0.35)
OCC_LATERAL = 0.20        # the outer corner, under the lid fold: from ~2 px outside the limbus, full ~7 px out (0.50)
OCC_WARM = 0.35           # the lid shadow on the white is warm: G and B drop by this x (1 - occlusion) (vertex colour)


def _lid_boundary(hb, side, sp):
    """One eye's lid outline in its polar UV frame: theta_b (rad) on a 361-step periodic angle grid (+u = medial),
    smoothed like the occlusion it drives."""
    import eyes as EY
    name = 'fissure_L' if side == 'L' else 'fissure_R'
    P = hb.F.canon_to_char(hb.V[hb.chains[name]])
    x, y, g = EY.eye_frame(side, sp)
    d = P - np.asarray(sp[f'eye_center_{side}'])
    dx, dy, dg = d @ x, d @ y, d @ g
    th = np.arctan2(np.hypot(dx, dy), dg)
    a = np.arctan2(dy, dx)
    am = np.mod(a if side == 'R' else np.pi - a, 2 * np.pi)       # +u = medial on both eyes' UVs
    order = np.argsort(am)
    am, tb = am[order], th[order]
    grid = np.linspace(0, 2 * np.pi, 361)
    tb_g = np.interp(grid, np.concatenate([am - 2 * np.pi, am, am + 2 * np.pi]), np.concatenate([tb, tb, tb]))
    k = np.exp(-0.5 * (np.arange(-12, 13) / 5.0) ** 2); k /= k.sum()
    return grid, np.convolve(np.concatenate([tb_g[-12:], tb_g, tb_g[:12]]), k, mode='same')[12:-12]


def _occ(th, ang, grid, tb_g):
    """Lid / lash occlusion on the eyeball at polar angle th (rad) and UV angle ang (rad, +u = medial)."""
    import eyes as EY
    thb = np.interp(np.mod(ang, 2 * np.pi), grid, tb_g)
    deg = np.pi / 180
    medial = np.clip(np.cos(ang), 0, 1)
    lateral = np.clip(-np.cos(ang), 0, 1)
    upper = np.clip(np.sin(ang), 0, 1)
    # contact shadow along the whole lid edge (lids, margin), weaker at the inner corner
    occ = 1.0 - (OCC_EDGE[0] - OCC_EDGE[1] * medial ** 2) * C.smoothstep(thb - 9 * deg, thb + 1.5 * deg, th)
    # the upper lid and its lashes shade the top of the eye (iris and sclera)
    occ = occ * (1.0 - OCC_UPPER * upper ** 0.8 * C.smoothstep(thb - 15 * deg, thb - 2 * deg, th))
    # the outer corner sits under the lid fold (strongest in its upper part: the photo's lower outer white stays bright)
    occ = occ * (1.0 - OCC_LATERAL * lateral ** 1.5 * (0.30 + 0.70 * C.smoothstep(-0.60, -0.10, np.sin(ang)))
                 * C.smoothstep(EY.THETA_IRIS + 6 * deg, EY.THETA_IRIS + 17 * deg, th))
    return occ


def eye_occlusion(hb, size=512):
    """Occlusion texture on the eyes' polar UVs from the real lid outline: the lids and lashes shade
    the eyeball near the opening's edge. three.js applies it to the IBL diffuse, specular and the clear
    coat - without it the coat's grazing sky reflection draws a bright ring around each eye.

    Matched to the photo with the lash cards in place (columns through the whites, photo vs browser capture
    without the environment's lens): the inner white stays bright up to the lid (Kyle's right: photo L56-101,
    render L52-100); the outer white is shaded under the lid and the outer lashes (photo L36-71); the top of
    the iris is in the lid's shadow.

    Per eye (round 3): both eyes share the texture (mirrored UVs), but their openings sit differently on the
    eyeballs (Kyle's left opening is ~4.5 deg lower on its eye than the right one: both of its lids lower), and a
    texture from the two outlines merged shaded the left eye's lower white too much and the right eye's outer
    white too little (left sclera 3-5 levels low). The texture now holds the lighter of the two eyes' occlusions;
    each eye's own, darker share goes into its vertex colour (eyes.SHADE_ATTR, multiplied into the base colour:
    diffuse only, the coat keeps the shared map's)."""
    import eyes as EY
    sp = C.spec()
    bounds = {side: _lid_boundary(hb, side, sp) for side in ('R', 'L')}
    vv, uu = np.mgrid[0:size, 0:size]
    u = (uu + 0.5) / size
    v = 1.0 - (vv + 0.5) / size
    rho = np.hypot(u - 0.5, v - 0.5)
    ang = np.mod(np.arctan2(v - 0.5, u - 0.5), 2 * np.pi)
    th = EY.uv_theta(rho)
    occ = np.maximum(_occ(th, ang, *bounds['R']), _occ(th, ang, *bounds['L']))
    path = C.tex_path('eyes_occlusion.png')
    C.save_png(path, np.dstack([occ, occ, occ]))
    # each eye's own occlusion relative to the texture's, per vertex
    _vc, _n, _f, rho_v, phi_v, _pp, back = EY._canonical_geometry()
    th_v = EY.uv_theta(np.minimum(rho_v, 0.5))
    g_max = max(EY.SCLERA_EYE_GAIN.values())
    scl = C.smoothstep(EY.THETA_IRIS, EY.THETA_IRIS + np.radians(2.5), th_v)      # 0 on the iris, 1 on the sclera
    for side in ('R', 'L'):
        ang_v = np.mod(phi_v if side == 'R' else np.pi - phi_v, 2 * np.pi)
        own = _occ(th_v, ang_v, *bounds[side])
        shared = np.maximum(_occ(th_v, ang_v, *bounds['R']), _occ(th_v, ang_v, *bounds['L']))
        f = np.clip(own / np.maximum(shared, 1e-6), 0.0, 1.0)
        f *= 1.0 + scl * (EY.SCLERA_EYE_GAIN[side] / g_max - 1.0)              # (the sclera's per-eye gain)
        # the lids' shadow on the white is warm (light through and off the lid skin): where the eye's own occlusion is
        # deep, green and blue drop by OCC_WARM x the shadow (the photo's shaded whites are red-brown, R-G ~45; a
        # neutral shadow plus the coat's sky read mauve)
        warm = 1.0 - OCC_WARM * (1.0 - np.clip(own, 0.0, 1.0)) * scl
        f3 = np.stack([f, f * warm, f * warm], -1)
        f3[back] = 1.0
        _set_shade(C.OBJ_EYE_L if side == 'L' else C.OBJ_EYE_R, f3)
    return path


def _set_shade(obj_name, f):
    """Write per-vertex factors f (N or N x 3, linear) into the eye mesh's shade colour attribute (eyes.SHADE_ATTR)."""
    if not C.HAVE_BPY:
        return
    import bpy
    import eyes as EY
    ob = bpy.data.objects.get(obj_name)
    if ob is None or ob.type != 'MESH':
        C.degraded('eye_extras', f'{obj_name} missing: its own lid occlusion is not applied')
        return
    me = ob.data
    attr = me.color_attributes.get(EY.SHADE_ATTR)
    if attr is None or len(attr.data) != len(f):
        C.degraded('eye_extras', f'{obj_name} has no per-vertex {EY.SHADE_ATTR} attribute ({len(f)} values): its own '
                                 'lid occlusion is not applied')
        return
    col = np.ones((len(f), 4), np.float32)
    f = np.asarray(f, np.float32)
    col[:, :3] = f if f.ndim == 2 else f[:, None]
    attr.data.foreach_set('color', col.ravel())
    me.update()


CATCHLIGHT = dict(theta_deg=4.5, radius=0.010, edge=0.0015, value=1.0)   # UV disc above the pupil centre, white


def add_catchlight(mat):
    """The photo's eyes each show a catchlight dot just above the pupil centre (the bright sky behind
    the photographer, lifted by the phone); the IBL reflection is too dim for it, so paint one on the iris
    texture (it moves with the gaze, as painted catchlights do).

    At the photo framing the iris texture is minified ~20x: whatever the painted size, the dot spreads over
    the ~1.5 px mip footprint, and only its energy sets how bright it reads. A flat white disc (CATCHLIGHT:
    0.010 UV ~ 0.26 mm radius, soft 0.0015 edge) packs the most energy into the smallest dot: without the
    environment's lens it peaks at L~170 / ~145 (Kyle's right / left) over 2-4 px above half-peak (photo
    L126 / L167, 2 px; the old soft Gaussian, 0.85 grey: L146 / L134 over 4 px)."""
    import bpy
    import eyes as EY
    node = next((n for n in mat.node_tree.nodes if n.type == 'TEX_IMAGE' and n.image is not None
                 and n.image.colorspace_settings.name == 'sRGB'), None)
    if node is None:
        C.degraded('eye_extras', f'material {mat.name} has no sRGB base-colour image: no catchlight painted')
        return
    src = Path(bpy.path.abspath(node.image.filepath))
    arr = C.read_image(src)
    h, w = arr.shape[:2]
    rho = float(EY.uv_rho(math.radians(CATCHLIGHT['theta_deg'])))
    cu, cv = 0.5, 0.5 + rho
    vv, uu = np.mgrid[0:h, 0:w]
    u = (uu + 0.5) / w
    v = 1.0 - (vv + 0.5) / h
    d = np.hypot(u - cu, v - cv)
    r, e = CATCHLIGHT['radius'], CATCHLIGHT['edge']
    a = 1.0 - C.smoothstep(r - e, r + e, d)
    lin = C.srgb_to_linear(arr[..., :3])
    lin = lin * (1 - a[..., None]) + CATCHLIGHT['value'] * a[..., None]
    out = C.linear_to_srgb(lin)
    if arr.shape[2] > 3:
        out = np.concatenate([out, arr[..., 3:]], -1)
    dst = C.tex_path(src.stem + '_cl.png')
    C.save_png(dst, out)
    node.image = C.load_image(str(dst), 'sRGB')
