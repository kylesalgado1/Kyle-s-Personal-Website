"""Eyeballs of the Kyle character: ``KM_Eye_L`` / ``KM_Eye_R`` + ``textures/eyes_basecolor.png``
(+ ``textures/eyes_normal.png``).

Standalone run (resets the scene, regenerates the textures, builds, renders and measures the
previews into ``previews/eyes/``)::

    $BLENDER -b --factory-startup --python kylemodel/src/eyes.py [-- --samples 64 --quick]

The numpy-only parts (``eye_info``, ``surface_radius``, ``measure_eye``, ``make_textures``) also
import under Blender's bundled python without bpy.

FRAME
-----
The character frame of ``common.py``: metres, Blender Z-up, Kyle faces -Y (toward the camera),
+X = Kyle's LEFT (photo right). Each eye object has its origin at ``C.spec()['eye_center_<side>']``
with identity rotation and unit scale; the mesh is built in world orientation with the cornea along
``C.spec()['gaze_<side>']`` (Kyle looks straight into the photo lens). Every vertex is weighted 1.0
to bone ``eye.L`` / ``eye.R`` (vertex group), whose head is the same centre, so the rig turns the
eye in place.

SHAPE
-----
A surface of revolution about the gaze axis (theta = polar angle from the gaze, measured at the
eye centre):
* sclera: sphere of radius ``C.EYEBALL_RADIUS``;
* cornea: sphere through the apex (``C.CORNEA_APEX_FROM_CENTER`` from the centre) and the circle of
  transverse radius ``C.IRIS_RADIUS`` on the sclera sphere (radius ``CORNEA_RADIUS`` ~8.1 mm, close to
  a real cornea's ~7.8 mm), centred ``CORNEA_OFFSET`` along the gaze from the eye centre;
* the two are joined by a polynomial smooth max (``BLEND_K``): no crease at the limbus.
The painted iris ends where the blended surface is exactly ``C.IRIS_RADIUS`` from the gaze axis
(``THETA_IRIS``); a vertex ring sits there. Vertex normals are the analytic surface normals.
``surface_radius(theta)``, ``surface_point(side, direction)`` and ``eye_info()`` give the lids the
exact surface to hug (the cornea stands up to 1 mm proud of the 12 mm sphere).

UVs AND TEXTURES
----------------
Polar projection about the gaze axis: the iris is the disc of radius ``UV_IRIS`` around (0.5, 0.5);
rho is linear in theta inside the iris and eases out (C1) to 0.5 at the back pole. +u points
medially (toward the nose) and +v up for BOTH eyes (the right eye's UVs are mirrored), so one
texture serves both. Texels outside the disc hold sclera colour (no mip bleed).
Iris: dark warm brown. Its mean albedo is measured from the photo (``iris_albedo_from_photo``): per
eye and channel, in linear light, (iris band 2.75-5.0 mm, catchlight and the lid-shadowed upper part
excluded - pupil-centre floor) / (bright sclera beside the limbus - floor) x the sclera albedo
``SCLERA_SRGB``; the floor removes the corneal veil, the ratio cancels the dusk light. Structure:
radial fibres, lighter trabeculae, crypts, a lighter wavy collarette, broken contraction furrows, a
pupillary ruff, a darker limbal ring and a near-black pupil of radius ``PUPIL_RADIUS`` (dusk).
Sclera: ``SCLERA_SRGB`` x ``SCLERA_GAIN`` (a warm, pinkish white calibrated to the photo's whites under the
subject light), darker and redder toward the outer canthus (``SCLERA_CORNER_TINT``), brighter and whiter toward the
inner one (``SCLERA_MEDIAL_GAIN``: the photo's inner white is the eye's brightest) and beside the iris
(``SCLERA_LIMBAL``), faint mottling and a few very faint vessels. Per eye, a vertex colour (``SHADE_ATTR``, written by
eye_extras.eye_occlusion) multiplies the base colour: each eye's own lid shadow and its sclera gain
(``SCLERA_EYE_GAIN``; the texture holds the brighter eye's). No catchlight is painted here (eye_extras.add_catchlight
paints one at assembly).
Material: no base-layer specular (``SPECULAR_LEVEL`` 0); the clear coat is the eye's mirror.
Normal map (base layer only; the coat keeps the smooth corneal normal, as glTF clearcoat does without
a clearcoatNormalTexture): inside the iris the base normal is bent to the gaze axis, so the iris is
shaded like the flat disc it is behind the cornea instead of like a dome (verified: under a sun from
above, top/bottom iris brightness 3.5:1 without it, 1.2:1 with it; mirror-consistent on both eyes),
plus subtle iris relief and a shallow limbal dip (too shallow to resolve in the raking test). The map
was checked with MikkTSpace tangents in Cycles; three.js r187 uses the unperturbed normal for the
clearcoat (source read), but no three.js render was checked here. Cycles' bump-shadowing term darkens
the bent iris normal (grey albedo under the preview sky: 85 % of a real flat disc on average, 73 % at
the bottom of the iris); three.js has no such term, so the web iris is expected (not measured) to read
~15 % brighter than the Cycles previews. Kill switch: ``FLAT_IRIS = 0`` (keeps the relief) or
``USE_NORMAL_MAP = False``; the cost is dome shading of the iris (diffuse only, under the preview sky:
top/bottom 2.3:1 without the bent normal vs 1.25:1 with it).
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

import numpy as np  # noqa: E402

if C.HAVE_BPY:
    import bpy  # noqa: E402

# ----------------------------------------------------------------------------- constants
MODULE = 'eyes'
TEX_BASE = 'eyes_basecolor.png'
TEX_NORMAL = 'eyes_normal.png'
TEX_SIZE = 1024
PREVIEW = C.PREVIEW_DIR / MODULE
SEED = 20261127

R_SCLERA = C.EYEBALL_RADIUS
APEX = C.CORNEA_APEX_FROM_CENTER
IRIS_R = C.IRIS_RADIUS
PUPIL_RADIUS = 0.0022            # dusk pupil (apparent, i.e. as seen through the cornea); the photo's
                                 # pupil/iris edge (50 % point ~3.5-4 px below the centre) suggests ~1.8-2 mm
BLEND_K = 0.00035                # smooth-max width at the limbus (the junction rises k/4 = 0.09 mm)
_LIMBUS_AXIAL = math.sqrt(R_SCLERA ** 2 - IRIS_R ** 2)
_SAG = APEX - _LIMBUS_AXIAL
CORNEA_RADIUS = (IRIS_R ** 2 + _SAG ** 2) / (2.0 * _SAG)
CORNEA_OFFSET = APEX - CORNEA_RADIUS      # corneal sphere centre, along the gaze from the eye centre

SEGMENTS = 48                     # vertices per ring
N_CORNEA_RINGS = 12               # rings from the apex to the iris edge (last one exactly on it)
SCLERA_RING_DEG = (33.5, 36.0, 39.0, 42.5, 46.5, 52.0, 59.0, 67.0, 76.0, 86.0, 98.0, 112.0, 128.0,
                   146.0, 164.0)
UV_IRIS = 0.24                    # iris disc radius in UV (~490 px across in the 1024 texture)

# Albedo convention (build_character.py): the textures and every preview here are calibrated under the
# plain environment light (C.setup_preview_world); build_character converts the base colour x ENV_E_FRONT
# for the subject light. The coat/specular are not converted, so under the subject light the corneal
# reflection is ~4-5x stronger relative to the diffuse than in these previews (see the report).
CALIBRATED_UNDER = 'environment'

SCLERA_SRGB = (215, 200, 195)     # reference white: the iris albedo is measured relative to it (iris_albedo_from_photo)
# The painted sclera is SCLERA_SRGB x SCLERA_GAIN (linear, per channel). Calibrated in the browser without the
# environment's lens against the photo's sclera (traced openings eroded 1 px, iris + 1.5 px excluded; photo
# [97 67 67] / [96 66 65] sRGB, Kyle's right / left): after the build's x ENV_E_FRONT the plain reference white
# read grey-mauve ([85 66 68] / [81 63 64], R-G 18 vs 30). The gain lowers G and B only: the corneal coat adds
# a sky reflection the albedo does not scale (~+0.04 R, +0.015 G/B linear), and with the lighter lid shadow
# (eye_extras OCC_*) the red channel already matched. The iris is unchanged.
SCLERA_GAIN = (1.0, 0.69, 0.64)
# round 3: the photo's whites are warm white where lit (beside the iris, and the inner white most: top quarter
# [122 98 99] / [123 93 94] sRGB, Kyle's right / left) and red-brown toward the corners; the render's read a uniform
# grey-mauve (top quarter [118 86 86] / [112 80 80]). Whiter beside the iris (SCLERA_MEDIAL_GAIN per channel,
# SCLERA_LIMBAL), redder toward the outer corner (SCLERA_CORNER_TINT)
SCLERA_MEDIAL_GAIN = (0.42, 0.60, 0.57)   # brighter, whiter inner sclera (photo: the inner white beside the iris is the brightest)
SCLERA_LIMBAL = (1.0, 1.07, 1.05)         # whiter sclera within ~3 mm of the iris, both sides
SCLERA_CORNER_TINT = (0.58, 0.36, 0.32)   # toward the outer corner (was 0.55, 0.38, 0.36: a mauve shade)
# per eye (one texture serves both): the texture's sclera is max(SCLERA_EYE_GAIN) x the above, each eye's vertex
# colour (SHADE_ATTR, eye_extras.eye_occlusion) takes it back to its own gain. Kyle's left white read 3-5 levels low
# (both views) with the same albedo as the right one. Round 4 (x 1.16 both): with the clump lashes as dense as the
# photo's lash band, the whites below the band read 6-9 levels under the photo's (eyes box, rows > 6 px below the lid)
SCLERA_EYE_GAIN = {'R': 1.16, 'L': 1.26}
PUPIL_LIN = (0.0035, 0.0030, 0.0030)
IRIS_GAIN = (1.0, 1.0, 1.0)       # manual per-channel gain on the photo-derived iris albedo (1 = as measured)
IRIS_BAND_MM = (2.75, 5.0)        # transverse radii of the iris band sampled in the photo and normalised in the texture

# material (glTF: base roughness 0.1 + KHR_materials_clearcoat 1.0 / 0.032). The coat is the tear film /
# cornea; the base layer is tissue under it, so its own specular is kept low (Cycles measured: level 0.5
# adds ~40 % to the lower iris under the sky and washes it out; three.js would stack it under the coat).
ROUGHNESS = 0.10
SPECULAR_LEVEL = 0.0              # no base-layer specular: the coat (tear film over the cornea) is the eye's only
                                  # mirror. Base specular on the bent iris normal reached F90 at grazing views and
                                  # painted the sky over the iris: from +-75-90 deg it read as an olive band
COAT = 1.0
COAT_ROUGHNESS = 0.032            # not 0.03: Blender's glTF exporter drops a coat roughness equal to its own
                                  # default (0.03) and three.js would then read the glTF default 0.0
NORMAL_STRENGTH = 1.0
USE_NORMAL_MAP = True
FLAT_IRIS = 1.0                   # 1 = iris base normal along the gaze (flat iris under the curved coat)
SHADE_ATTR = 'EyeShade'           # per-vertex colour multiplied into the base colour (eye_extras.eye_occlusion: each
                                  # eye's own lid occlusion relative to the shared occlusion texture)

_SHARP = str(C.ROOT / 'node_modules' / 'sharp')     # kylemodel's own sharp (package.json)


# ----------------------------------------------------------------------------- shape
def _smax(a, b, k):
    """Polynomial smooth maximum (C1; equals max(a, b) when |a - b| >= k)."""
    h = np.clip(0.5 + 0.5 * (a - b) / k, 0.0, 1.0)
    return a * h + b * (1.0 - h) + k * h * (1.0 - h)


def surface_radius(theta):
    """Distance from the eye centre to the eye surface at polar angle ``theta`` [rad] from the gaze."""
    th = np.asarray(theta, np.float64)
    s, c = np.sin(th), np.cos(th)
    t = CORNEA_OFFSET * c + np.sqrt(np.maximum(CORNEA_RADIUS ** 2 - (CORNEA_OFFSET * s) ** 2, 0.0))
    return _smax(t, R_SCLERA, BLEND_K)


def surface_radius_deriv(theta, eps=1e-6):
    th = np.asarray(theta, np.float64)
    return (surface_radius(th + eps) - surface_radius(th - eps)) / (2 * eps)


def _solve_theta_iris():
    lo, hi = 0.2, 0.8
    for _ in range(80):
        m = 0.5 * (lo + hi)
        if float(surface_radius(m)) * math.sin(m) < IRIS_R:
            lo = m
        else:
            hi = m
    return 0.5 * (lo + hi)


THETA_IRIS = _solve_theta_iris()          # polar angle of the painted iris edge (29.19 deg)


def _solve_theta_for_transverse(rt):
    lo, hi = 0.0, THETA_IRIS
    for _ in range(80):
        m = 0.5 * (lo + hi)
        if float(surface_radius(m)) * math.sin(m) < rt:
            lo = m
        else:
            hi = m
    return 0.5 * (lo + hi)


THETA_PUPIL = _solve_theta_for_transverse(PUPIL_RADIUS)      # informational (eye_info)


def ring_angles():
    """Polar angles [rad] of the vertex rings (poles excluded), apex -> back."""
    cornea = [THETA_IRIS * k / N_CORNEA_RINGS for k in range(1, N_CORNEA_RINGS + 1)]
    sclera = [math.radians(d) for d in SCLERA_RING_DEG]
    assert sclera[0] > THETA_IRIS + 1e-3
    return np.array(cornea + sclera)


# ----------------------------------------------------------------------------- UV mapping
_UV_P = UV_IRIS * (math.pi - THETA_IRIS) / (THETA_IRIS * (0.5 - UV_IRIS))   # C1 at the iris edge


def uv_rho(theta):
    """UV radius from (0.5, 0.5) for polar angle theta: linear in the iris, eases out to 0.5 at the back."""
    th = np.asarray(theta, np.float64)
    t = np.clip((th - THETA_IRIS) / (math.pi - THETA_IRIS), 0.0, 1.0)
    return np.where(th <= THETA_IRIS, UV_IRIS * th / THETA_IRIS,
                    UV_IRIS + (0.5 - UV_IRIS) * (1.0 - (1.0 - t) ** _UV_P))


def uv_theta(rho):
    """Inverse of ``uv_rho`` (rho clamped to [0, 0.5])."""
    r = np.clip(np.asarray(rho, np.float64), 0.0, 0.5)
    q = np.clip((r - UV_IRIS) / (0.5 - UV_IRIS), 0.0, 1.0)
    t = 1.0 - (1.0 - q) ** (1.0 / _UV_P)
    return np.where(r <= UV_IRIS, r / UV_IRIS * THETA_IRIS, THETA_IRIS + t * (math.pi - THETA_IRIS))


# ----------------------------------------------------------------------------- frames + info
def eye_frame(side, sp=None):
    """Right-handed (x, y, g): g = gaze, y = up (world +Z projected), x = y cross g (~ +X, Kyle's left)."""
    sp = sp or C.spec()
    g = np.asarray(sp[f'gaze_{side}'], np.float64)
    g = g / np.linalg.norm(g)
    x = np.cross([0.0, 0.0, 1.0], g)
    x /= np.linalg.norm(x)
    y = np.cross(g, x)
    return x, y, g


def medial_axis(side, sp=None):
    """Unit vector toward the nose, perpendicular to the gaze (texture +u)."""
    x, _, _ = eye_frame(side, sp)
    return -x if side == 'L' else x


def surface_point(side, direction, sp=None):
    """Points on the (rest pose) eye surface along world ``direction`` (N, 3) from the eye centre."""
    sp = sp or C.spec()
    d = np.atleast_2d(np.asarray(direction, np.float64))
    d = d / np.linalg.norm(d, axis=1, keepdims=True)
    g = np.asarray(sp[f'gaze_{side}'], np.float64)
    th = np.arccos(np.clip(d @ g, -1.0, 1.0))
    return np.asarray(sp[f'eye_center_{side}']) + d * surface_radius(th)[:, None]


def eye_info(sp=None) -> dict:
    """Everything the lid/head builders need about the eyes (character frame, metres, radians).

    Keys mirror ``C.spec()``: ``eye_center_L/R``, ``gaze_L/R``, ``cornea_apex_L/R``; plus the eye frames
    (``x_axis_*``, ``up_*``, ``medial_*``), radii, the corneal sphere, the iris/pupil edges and a sampled
    profile ``profile_theta`` -> ``profile_r`` (distance centre -> surface; use ``surface_radius`` for
    exact values). Lids should rest ~0.2-0.5 mm outside ``surface_radius`` (the cornea bulges up to
    ``cornea_apex_from_center - sclera_radius`` = 1 mm above the sclera sphere)."""
    sp = sp or C.spec()
    out = {
        'frame': 'character frame (metres, Blender Z-up, Kyle faces -Y, +X = Kyle\'s left)',
        'objects': {'L': C.OBJ_EYE_L, 'R': C.OBJ_EYE_R},
        'bones': {'L': C.BONE_EYE_L, 'R': C.BONE_EYE_R},
        'material': C.MAT_EYE,
        'sclera_radius': R_SCLERA,
        'cornea_apex_from_center': APEX,
        'cornea_radius': CORNEA_RADIUS,
        'cornea_sphere_offset': CORNEA_OFFSET,
        'limbus_blend_k': BLEND_K,
        'iris_radius': IRIS_R,
        'iris_edge_theta': THETA_IRIS,
        'iris_edge_axial': float(surface_radius(THETA_IRIS) * math.cos(THETA_IRIS)),
        'pupil_radius': PUPIL_RADIUS,
        'pupil_edge_theta': THETA_PUPIL,
        'uv_iris_radius': UV_IRIS,
        'profile_theta': np.linspace(0.0, math.pi, 181),
        'surface_radius': surface_radius,
        'surface_point': surface_point,
    }
    out['profile_r'] = surface_radius(out['profile_theta'])
    for side in ('L', 'R'):
        x, y, g = eye_frame(side, sp)
        out[f'eye_center_{side}'] = np.asarray(sp[f'eye_center_{side}'], np.float64).copy()
        out[f'gaze_{side}'] = g
        out[f'cornea_apex_{side}'] = out[f'eye_center_{side}'] + g * APEX
        out[f'x_axis_{side}'] = x
        out[f'up_{side}'] = y
        out[f'medial_{side}'] = -x if side == 'L' else x
    return out


# ----------------------------------------------------------------------------- mesh arrays
def _canonical_geometry():
    """Vertices/normals in the eye frame (x, y, g as columns), faces, per-vertex polar UV coords."""
    th = ring_angles()
    nr = len(th)
    ph = np.arange(SEGMENTS) * (2.0 * math.pi / SEGMENTS)
    r = surface_radius(th)
    dr = surface_radius_deriv(th)
    st, ct = np.sin(th)[:, None], np.cos(th)[:, None]
    cp, sp_ = np.cos(ph)[None, :], np.sin(ph)[None, :]
    one = np.ones_like(cp)
    d = np.stack([st * cp, st * sp_, ct * one], -1)
    that = np.stack([ct * cp, ct * sp_, -st * one], -1)
    P = r[:, None, None] * d
    N = r[:, None, None] * d - dr[:, None, None] * that
    N /= np.linalg.norm(N, axis=-1, keepdims=True)
    verts = np.concatenate([[[0.0, 0.0, APEX]], P.reshape(-1, 3), [[0.0, 0.0, -R_SCLERA]]])
    normals = np.concatenate([[[0.0, 0.0, 1.0]], N.reshape(-1, 3), [[0.0, 0.0, -1.0]]])
    rho = np.concatenate([[0.0], np.repeat(uv_rho(th), SEGMENTS), [0.5]])
    phi = np.concatenate([[0.0], np.tile(ph, nr), [0.0]])
    back = len(verts) - 1
    ring = lambda i, j: 1 + i * SEGMENTS + (j % SEGMENTS)  # noqa: E731
    faces, pole_phi = [], []
    for j in range(SEGMENTS):
        faces.append((0, ring(0, j), ring(0, j + 1)))
        pole_phi.append(None)
    for i in range(nr - 1):
        for j in range(SEGMENTS):
            faces.append((ring(i, j), ring(i + 1, j), ring(i + 1, j + 1), ring(i, j + 1)))
            pole_phi.append(None)
    for j in range(SEGMENTS):
        faces.append((ring(nr - 1, j), back, ring(nr - 1, j + 1)))
        pole_phi.append((j + 0.5) * 2.0 * math.pi / SEGMENTS)
    return verts, normals, faces, rho, phi, pole_phi, back


def mesh_arrays(side, sp=None):
    """World-oriented vertex offsets from the eye centre, normals, faces, per-corner UVs."""
    sp = sp or C.spec()
    x, y, g = eye_frame(side, sp)
    R = np.column_stack([x, y, g])
    verts_c, normals_c, faces, rho, phi, pole_phi, back = _canonical_geometry()
    verts = verts_c @ R.T
    normals = normals_c @ R.T
    sgn = -1.0 if side == 'L' else 1.0         # +u = medial: -x for the left eye, +x for the right
    uvs = []
    for f, pp in zip(faces, pole_phi):
        for vi in f:
            if vi == back:
                a, rr = pp, 0.5
            else:
                a, rr = phi[vi], rho[vi]
            uvs.append((0.5 + sgn * rr * math.cos(a), 0.5 + rr * math.sin(a)))
    return verts, normals, faces, np.asarray(uvs, np.float64)


# ----------------------------------------------------------------------------- photo measurement
def _poly_y(poly, x):
    p = np.asarray(poly, np.float64)
    o = np.argsort(p[:, 0])
    return np.interp(x, p[o, 0], p[o, 1])


def eye_window(side, pad_x=46, pad_y=30):
    e = C.landmarks()[f'eye_{side}']
    cx, cy = e['iris_center']
    return slice(int(cy) - pad_y, int(cy) + pad_y), slice(int(cx) - pad_x, int(cx) + pad_x)


def lid_opening_alpha(xx, yy, side, soft=1.0):
    """Soft inside-mask (0..1) of the photo's lid opening (landmark polylines) at photo coords xx, yy."""
    e = C.landmarks()[f'eye_{side}']
    up = _poly_y(e['upper'], xx)
    lo = _poly_y(e['lower'], xx)
    x0, x1 = sorted((e['outer'][0], e['inner'][0]))
    dist = np.minimum.reduce([yy - up, lo - yy, xx - x0, x1 - xx])
    return np.clip(dist / soft + 0.5, 0.0, 1.0)


def measure_eye(img_lin, side, sp=None):
    """Linear-light statistics of one eye inside the photo's lid opening (same regions for the photo
    and for renders through the photo camera). Returns band (iris 2.75-5 mm), floor (pupil centre),
    sclera (bright sclera beside the limbus), Q = (band - floor) / (sclera - floor), radial profile."""
    sp = sp or C.spec()
    mmpp = sp['mm_per_px_at_eyes']
    e = C.landmarks()[f'eye_{side}']
    ys, xs = eye_window(side)
    yy, xx = np.mgrid[ys, xs].astype(np.float64) + 0.5
    P = np.asarray(img_lin[ys, xs, :3], np.float64)
    up = _poly_y(e['upper'], xx)
    lo = _poly_y(e['lower'], xx)
    x0, x1 = sorted((e['outer'][0], e['inner'][0]))
    opening = (yy > up + 0.5) & (yy < lo - 0.5) & (xx > x0 + 0.5) & (xx < x1 - 0.5)
    cx, cy = e['iris_center']
    d = np.hypot(xx - cx, yy - cy)
    catch = np.hypot(xx - e['catchlight'][0], yy - e['catchlight'][1]) < 2.5
    r_iris = IRIS_R * 1e3 / mmpp
    ring = opening & ~catch & (d >= IRIS_BAND_MM[0] / mmpp) & (d <= IRIS_BAND_MM[1] / mmpp)
    band = ring & (yy > cy - 2.0)            # the upper part of the iris sits in the lid shadow
    band_all = ring & (yy > up + 3.0)
    floor_m = opening & ~catch & (d < 3.5)
    beside = (opening & (d >= r_iris + 1.5) & (d <= r_iris + 6.0) & (np.abs(yy - cy) <= 4.0)
              & (yy > up + 1.5) & (yy < lo - 1.5))
    lum_w = np.array([0.2126, 0.7152, 0.0722])
    band_v = P[band].mean(0)
    band_all_v = P[band_all].mean(0)
    floor_v = np.percentile(P[floor_m], 25, axis=0)
    sv = P[beside]
    sl = sv @ lum_w
    scl_v = sv[sl >= np.percentile(sl, 60)].mean(0)
    den = np.maximum(scl_v - floor_v, 1e-6)
    Q = (band_v - floor_v) / den
    prof = []
    lower = opening & ~catch & (yy > cy)
    for a in np.arange(0.0, 16.0, 1.0):
        m = lower & (d >= a) & (d < a + 1.0)
        prof.append(P[m].mean(0).tolist() if m.any() else None)
    return {'band': band_v, 'band_all': band_all_v, 'floor': floor_v, 'sclera': scl_v, 'Q': Q,
            'Q_all': (band_all_v - floor_v) / den, 'veil_ratio': floor_v / np.maximum(scl_v, 1e-6),
            'n': (int(band.sum()), int(floor_m.sum()), int(beside.sum())), 'profile_lower': prof}


def iris_albedo_from_photo(verbose=False):
    """Mean linear albedo of the iris band (2.75-5 mm, below 2 px above the iris centre), from the photo
    (see module docstring). Mean of both eyes (they agree within ~10 %)."""
    img = C.srgb_to_linear(C.photo())
    S = C.srgb_to_linear(np.array(SCLERA_SRGB) / 255.0)
    qs = []
    for side in ('R', 'L'):
        m = measure_eye(img, side)
        qs.append(m['Q'])
        if verbose:
            print(f'[eyes] photo eye_{side}: band {np.round(m["band"], 4)} floor {np.round(m["floor"], 4)} '
                  f'sclera {np.round(m["sclera"], 4)} Q {np.round(m["Q"], 4)} -> albedo {np.round(m["Q"] * S, 4)} '
                  f'(sRGB {np.round(C.linear_to_srgb(m["Q"] * S) * 255)})')
    A = np.mean(qs, axis=0) * S * np.asarray(IRIS_GAIN)
    return A


# ----------------------------------------------------------------------------- noise helpers
def _pnoise1(psi, rng, kmin=2, kmax=24, beta=1.0):
    """Periodic 1D noise in psi (zero mean, ~unit std)."""
    k = np.arange(kmin, kmax + 1)
    a = rng.normal(size=k.size) * k.astype(np.float64) ** -beta
    ph = rng.uniform(0.0, 2.0 * math.pi, k.size)
    psi = np.asarray(psi, np.float64)
    out = np.zeros_like(psi)
    for ai, ki, pi in zip(a, k, ph):
        out += ai * np.cos(ki * psi + pi)
    return out / (math.sqrt(0.5 * float((a ** 2).sum())) + 1e-12)


def _vnoise_wrap(y, x, g):
    """Smoothstep value noise on grid g (gy, gx), y clamped, x periodic (period gx)."""
    gy, gx = g.shape
    y = np.clip(y, 0.0, gy - 1.001)
    y0 = np.floor(y).astype(np.int64)
    ty = y - y0
    ty = ty * ty * (3 - 2 * ty)
    xf = np.mod(x, gx)
    x0 = np.floor(xf).astype(np.int64) % gx
    tx = xf - np.floor(xf)
    tx = tx * tx * (3 - 2 * tx)
    x1 = (x0 + 1) % gx
    a = g[y0, x0] * (1 - tx) + g[y0, x1] * tx
    b = g[y0 + 1, x0] * (1 - tx) + g[y0 + 1, x1] * tx
    return a * (1 - ty) + b * ty


def _sample_polar(field, s_mm, psi, s_max):
    """Bilinear lookup of a polar raster (ns, npsi[, C]) at transverse radius s_mm and angle psi."""
    ns, npsi = field.shape[:2]
    fy = np.clip(s_mm / s_max * ns - 0.5, 0.0, ns - 1.001)
    y0 = np.floor(fy).astype(np.int64)
    ty = fy - y0
    fx = np.mod(psi, 2.0 * math.pi) / (2.0 * math.pi) * npsi
    x0 = np.floor(fx).astype(np.int64) % npsi
    tx = fx - np.floor(fx)
    x1 = (x0 + 1) % npsi
    if field.ndim == 3:
        ty, tx = ty[..., None], tx[..., None]
    a = field[y0, x0] * (1 - tx) + field[y0, x1] * tx
    b = field[y0 + 1, x0] * (1 - tx) + field[y0 + 1, x1] * tx
    return a * (1 - ty) + b * ty


# ----------------------------------------------------------------------------- iris (polar raster)
IRIS_NS, IRIS_NPSI, IRIS_SMAX = 400, 2048, 6.6     # rows over 0..IRIS_SMAX mm, columns over 2 pi


def _stamp_strokes(cov, s, rng, n, s_lo, s_hi, len_rng, width_rng, amp_rng, mode='max'):
    """Radial strokes (fibres/trabeculae) with a Gaussian cross-section into a polar raster."""
    ns, npsi = cov.shape
    ds = s[1] - s[0]
    cpr = npsi / (2.0 * math.pi)          # columns per radian
    for _ in range(n):
        psi0 = rng.uniform(0.0, 2.0 * math.pi)
        a = rng.uniform(*s_lo) if np.ndim(s_lo) else s_lo
        a = float(a)
        length = rng.uniform(*len_rng)
        b = min(a + length, s_hi)
        if b - a < 0.15:
            continue
        w = rng.uniform(*width_rng)
        amp = rng.uniform(*amp_rng)
        curl = rng.normal(0.0, 0.025)            # rad per mm (gentle sweep)
        wav_a, wav_f, wav_p = rng.uniform(0.0, 0.05), rng.uniform(1.0, 4.0), rng.uniform(0, 6.3)
        r0 = int(max(0, math.floor(a / ds)))
        r1 = int(min(ns - 1, math.ceil(b / ds)))
        rows = np.arange(r0, r1 + 1)
        sr = s[rows]
        u = np.clip((sr - a) / (b - a), 0.0, 1.0)
        env = np.sin(np.pi * u) ** 0.6
        cen = psi0 + curl * (sr - a) + wav_a / np.maximum(sr, 0.5) * np.sin(wav_f * sr + wav_p)
        half = int(math.ceil(3.0 * w / max(a, 0.6) * cpr)) + 1
        offs = np.arange(-half, half + 1)
        c0 = np.round(cen * cpr).astype(np.int64)
        cols = c0[:, None] + offs[None, :]
        dpsi = cols / cpr - cen[:, None]
        val = amp * env[:, None] * np.exp(-0.5 * (dpsi * sr[:, None] / w) ** 2)
        rr = np.broadcast_to(rows[:, None], cols.shape)
        cc = np.mod(cols, npsi)
        if mode == 'max':
            cov[rr, cc] = np.maximum(cov[rr, cc], val)
        else:
            cov[rr, cc] += val
    return cov


def _iris_polar(A):
    """Iris colour (linear RGB) and relief height [mm] on the polar raster (rows = transverse radius)."""
    rng = np.random.default_rng(SEED + 1)
    ns, npsi, smax = IRIS_NS, IRIS_NPSI, IRIS_SMAX
    s = (np.arange(ns) + 0.5) / ns * smax
    psi = np.arange(npsi) / npsi * 2.0 * math.pi
    S = s[:, None]
    P = PUPIL_RADIUS * 1e3
    E = IRIS_R * 1e3
    pup = P + 0.012 * _pnoise1(psi, rng, 4, 40, 0.9)[None, :]
    col = P + 1.15 + 0.20 * _pnoise1(psi, rng, 3, 22, 1.1)[None, :]       # wavy collarette

    # domain-warped anisotropic value noise -> radial fibres
    gw = rng.random((5, 14))
    warp = 0.05 * (_vnoise_wrap(S / smax * 3.0, psi[None, :] / (2 * math.pi) * 14, gw) - 0.5)
    fib = np.zeros((ns, npsi))
    tot = 0.0
    for cs, cp, amp in ((4, 160, 1.0), (7, 330, 0.6), (11, 700, 0.3), (16, 1400, 0.12)):
        g = rng.random((cs + 2, cp))
        fib += amp * _vnoise_wrap(S / smax * cs, (psi[None, :] + warp) / (2 * math.pi) * cp, g)
        tot += amp
    fib /= tot
    fib = (fib - fib.mean()) / (fib.std() + 1e-9)
    # broad patches of lighter / darker stroma
    gp = rng.random((5, 26))
    patch = _vnoise_wrap(S / smax * 3.0, psi[None, :] / (2 * math.pi) * 26, gp)
    patch = (patch - patch.mean()) / (patch.std() + 1e-9)

    # lighter trabeculae (two populations: pupillary zone, ciliary zone)
    tra = np.zeros((ns, npsi))
    _stamp_strokes(tra, s, rng, 260, (P + 0.10, P + 1.0), E - 0.25, (0.5, 1.6), (0.025, 0.06), (0.35, 1.0))
    _stamp_strokes(tra, s, rng, 420, (P + 1.0, E - 1.0), E - 0.20, (0.6, 2.4), (0.025, 0.07), (0.3, 0.9))
    # crypts: dark, radially elongated lacunae near the collarette and in the ciliary zone
    cry = np.zeros((ns, npsi))
    cpr = npsi / (2.0 * math.pi)
    for _ in range(40):
        psi0 = rng.uniform(0, 2 * math.pi)
        c_base = P + 1.15
        s0 = c_base + rng.uniform(-0.35, 1.6)
        ss, st = rng.uniform(0.10, 0.28), rng.uniform(0.04, 0.11)
        depth = rng.uniform(0.5, 1.0)
        r0, r1 = max(0, int((s0 - 3 * ss) / smax * ns)), min(ns - 1, int((s0 + 3 * ss) / smax * ns) + 1)
        rows = np.arange(r0, r1 + 1)
        half = int(math.ceil(3 * st / max(s0 - 3 * ss, 1.0) * cpr)) + 1
        cols = np.round(psi0 * cpr).astype(np.int64) + np.arange(-half, half + 1)
        sr = s[rows][:, None]
        dps = cols[None, :] / cpr - psi0
        val = depth * np.exp(-0.5 * ((sr - s0) / ss) ** 2 - 0.5 * (dps * sr / st) ** 2)
        rr = np.broadcast_to(rows[:, None], val.shape)
        cc = np.broadcast_to(np.mod(cols, npsi)[None, :], val.shape)
        cry[rr, cc] = np.maximum(cry[rr, cc], val)
    # contraction furrows: broken concentric dark arcs in the outer ciliary zone
    fur = np.zeros((ns, npsi))
    for k in range(3):
        sk = E - rng.uniform(0.35, 1.45)
        wob = 0.05 * _pnoise1(psi, rng, 3, 30, 1.0)[None, :]
        gate = C.smoothstep(0.15, 0.75, _pnoise1(psi, rng, 2, 14, 0.8))[None, :]
        fur = np.maximum(fur, gate * np.exp(-0.5 * ((S - sk - wob) / 0.045) ** 2))
    # collarette ridge
    gcol = rng.random((3, 40))
    colmod = 0.7 + 0.6 * _vnoise_wrap(np.zeros_like(psi)[None, :] + 1.0, psi[None, :] / (2 * math.pi) * 40, gcol)
    ridge = np.exp(-0.5 * ((S - col) / 0.13) ** 2) * colmod

    # luminance multiplier around the band mean. The photo's iris is flat across the horizontal
    # sectors (its bottom-up brightening is lid shadow / light, not albedo) with a darker limbal ring
    # at 5.0-5.9 mm; the pupillary zone is slightly darker.
    t_cil = np.clip((S - col) / np.maximum(E - 0.8 - col, 0.1), 0.0, 1.0)
    zone = np.where(S < col, 0.82 + 0.13 * np.clip((S - pup) / np.maximum(col - pup, 0.1), 0, 1),
                    1.00 + 0.06 * t_cil)
    lum = zone * (1.0 + 0.10 * fib) * (1.0 + 0.08 * patch) * (1.0 + 0.25 * tra) * (1.0 - 0.45 * cry) \
        * (1.0 - 0.18 * fur) * (1.0 + 0.25 * ridge)
    limbal = C.smoothstep(E - 0.85, E - 0.20, S)
    lum *= 1.0 - 0.40 * limbal
    lum = np.maximum(lum, 0.05)

    # colour tints (multipliers on A): golden strands/collarette, redder pupillary zone, greyer limbal ring
    rgb = np.repeat(lum[..., None], 3, axis=2)
    golden = np.array([1.0, 1.10, 0.95]) - 1.0
    rgb *= 1.0 + np.clip(0.8 * tra + 0.7 * ridge, 0, 1)[..., None] * golden
    red = np.array([1.04, 0.90, 0.88]) - 1.0
    rgb *= 1.0 + (S < col)[..., None] * red
    grey = np.array([0.94, 1.0, 1.10]) - 1.0
    rgb *= 1.0 + limbal[..., None] * grey
    rgb *= np.asarray(A)[None, None, :]

    # normalise: area-weighted band mean == A (per channel)
    band = ((S >= IRIS_BAND_MM[0]) & (S <= IRIS_BAND_MM[1])) * S
    band = np.broadcast_to(band, (ns, npsi))
    mean = (rgb * band[..., None]).sum((0, 1)) / band.sum()
    rgb *= (np.asarray(A) / mean)[None, None, :]

    # pupillary ruff (thin, finely crenellated, dark brown) and pupil (absolute)
    ruff = np.exp(-0.5 * ((S - (pup + 0.045)) / 0.04) ** 2) * (0.8 + 0.2 * np.cos(90 * psi))[None, :]
    rgb = rgb * (1 - 0.8 * ruff[..., None]) + 0.8 * ruff[..., None] * (np.asarray(A) * 0.25)
    pm = 1.0 - C.smoothstep(pup - 0.025, pup + 0.025, S)
    rgb = rgb * (1 - pm[..., None]) + pm[..., None] * np.asarray(PUPIL_LIN)

    # relief [mm] (seen only through the base-layer normal map)
    h = 0.003 * fib + 0.010 * tra - 0.020 * cry - 0.008 * fur + 0.020 * ridge
    h = h * (1 - pm) - 0.01 * pm
    return rgb, h, {'pupil_mm': P, 'collarette_mm_mean': float(col.mean())}


# ----------------------------------------------------------------------------- sclera (texture space)
def _texel_polar(n):
    c = (np.arange(n) + 0.5) / n
    u = np.broadcast_to(c[None, :], (n, n))
    v = np.broadcast_to(1.0 - c[:, None], (n, n))      # row 0 = top = v ~ 1
    du, dv = u - 0.5, v - 0.5
    return np.hypot(du, dv), np.arctan2(dv, du)        # psi: 0 = medial (+u), pi/2 = up (+v)


def _px_per_mm(theta, n):
    r = surface_radius(theta) * 1e3
    dth = 1e-4
    drho = (uv_rho(theta + dth) - uv_rho(theta - dth)) / (2 * dth)
    rad = drho * n / r
    tan = uv_rho(theta) * n / (r * max(math.sin(theta), 1e-3))
    return 0.5 * (rad + tan)


def _vessels(n, rng):
    """Coverage (0..1) of a few faint conjunctival vessels running from the canthi toward the limbus."""
    cov = np.zeros((n, n))

    def to_px(th, ps):
        rho = uv_rho(th)
        return (0.5 + rho * np.cos(ps)) * n - 0.5, (0.5 - rho * np.sin(ps)) * n - 0.5

    def draw(th, ps, wid, alp):
        xs, ys = to_px(np.asarray(th), np.asarray(ps))
        for k in range(len(xs) - 1):
            sig = max(0.5 * wid[k] * _px_per_mm(th[k], n), 0.45)
            pad = 3.0 * sig + 1.0
            xa, ya, xb, yb = xs[k], ys[k], xs[k + 1], ys[k + 1]
            ix0, ix1 = int(max(0, math.floor(min(xa, xb) - pad))), int(min(n - 1, math.ceil(max(xa, xb) + pad)))
            iy0, iy1 = int(max(0, math.floor(min(ya, yb) - pad))), int(min(n - 1, math.ceil(max(ya, yb) + pad)))
            if ix1 < ix0 or iy1 < iy0:
                continue
            X, Y = np.meshgrid(np.arange(ix0, ix1 + 1), np.arange(iy0, iy1 + 1))
            vx, vy = xb - xa, yb - ya
            L2 = vx * vx + vy * vy + 1e-12
            t = np.clip(((X - xa) * vx + (Y - ya) * vy) / L2, 0, 1)
            dd = np.hypot(X - (xa + t * vx), Y - (ya + t * vy))
            val = alp[k] * np.exp(-0.5 * (dd / sig) ** 2)
            sub = cov[iy0:iy1 + 1, ix0:ix1 + 1]
            np.maximum(sub, val, out=sub)

    def walk(th, ps, th_end, w0, w1, a0, drift, branch_p, depth=0):
        T, Pp = [], []
        while th > th_end and len(T) < 80:
            T.append(th)
            Pp.append(ps)
            th -= math.radians(rng.uniform(0.7, 1.4))
            drift = 0.88 * drift + math.radians(rng.normal(0.0, 0.45))
            ps += drift
        if len(T) < 3:
            return
        m = len(T)
        wid = np.linspace(w0, w1, m)
        alp = a0 * np.linspace(1.0, 0.35, m) * C.smoothstep(0, 3, np.arange(m))
        draw(T, Pp, wid, alp)
        if depth < 1:
            for k in range(1, m - 3):
                if rng.random() < branch_p:
                    walk(T[k], Pp[k], max(th_end, T[k] - math.radians(rng.uniform(6, 14))), wid[k] * 0.6,
                         0.012, a0 * 0.7, math.radians(rng.choice([-1, 1]) * rng.uniform(0.8, 2.0)), 0.0,
                         depth + 1)

    for centre, count, alpha in ((0.0, 5, 0.30), (math.pi, 4, 0.24)):
        for _ in range(count):
            th0 = math.radians(rng.uniform(70.0, 92.0))
            ps0 = centre + math.radians(rng.uniform(-34.0, 34.0))
            walk(th0, ps0, math.radians(rng.uniform(40.0, 58.0)), rng.uniform(0.045, 0.07), 0.018,
                 alpha * rng.uniform(0.6, 1.0), math.radians(rng.normal(0, 0.6)), 0.10)
    return cov


def sclera_albedo():
    """Linear albedo of the painted sclera (environment-calibrated, like the whole texture; the brighter eye's,
    SCLERA_EYE_GAIN)."""
    return C.srgb_to_linear(np.array(SCLERA_SRGB) / 255.0) * np.asarray(SCLERA_GAIN, float) * max(SCLERA_EYE_GAIN.values())


def _sclera(theta, psi, s_mm, rng, n):
    S = sclera_albedo()
    cp = np.cos(psi)
    # toward the corners the sclera darkens and reddens, at the lateral corner (review: the photo's outer
    # corners read ~0.35 of the near-limbus luminance); +u (cos psi > 0) is medial, where the photo's sclera
    # stays white up to the caruncle (the lid margin, not the eyeball, carries the pink there)
    corner = C.smoothstep(math.radians(40), math.radians(80), theta) * cp ** 2 * np.where(cp < 0, 1.0, 0.25)
    tint = 1.0 + corner[..., None] * (np.array(SCLERA_CORNER_TINT) - 1.0)
    mott = C.value_noise((n, n), 9, seed=SEED + 7, octaves=4) - 0.5
    mott_c = C.value_noise((n, n), 5, seed=SEED + 8, octaves=3) - 0.5
    rgb = S[None, None, :] * tint * (1.0 + 0.06 * mott[..., None]) \
        * (1.0 + 0.04 * mott_c[..., None] * np.array([0.3, -0.6, -0.6]))
    near = (1.0 - C.smoothstep(IRIS_R * 1e3, IRIS_R * 1e3 + 0.6, s_mm)) * (theta < THETA_IRIS + 0.3)
    rgb *= 1.0 + near[..., None] * (np.array([0.97, 0.98, 1.0]) - 1.0)
    # the inner sclera is the eye's brightest white in the photo (L89-118 beside the iris, the outer L57-96)
    medial = np.clip(cp, 0, 1) ** 1.5 * (1.0 - C.smoothstep(math.radians(50), math.radians(88), theta))
    limbal = 1.0 - C.smoothstep(THETA_IRIS + math.radians(2.0), THETA_IRIS + math.radians(16.0), theta)
    rgb = rgb * (1.0 + limbal[..., None] * (np.array(SCLERA_LIMBAL) - 1.0))
    rgb = np.minimum(rgb * (1.0 + np.array(SCLERA_MEDIAL_GAIN) * medial[..., None]), 0.92)
    ves = _vessels(n, rng)
    rgb *= 1.0 - ves[..., None] * (1.0 - np.array([0.80, 0.46, 0.46]))
    h = 0.004 * (C.value_noise((n, n), 40, seed=SEED + 9, octaves=3) - 0.5) + 0.012 * ves
    return rgb, h


# ----------------------------------------------------------------------------- textures
def _normal_from_height(h_mm, theta, psi, n, flat_w=None):
    """Tangent-space normal map (OpenGL +Y = +v) for the polar UV mapping, from a height field in mm.

    Uses the exact surface Jacobian of the UV mapping: grad_s h = J (J^T J)^-1 [dh/du, dh/dv]; the
    tangent frame is T = dP/du, B = dP/dv orthogonalised (what MikkTSpace reconstructs), N outward.
    ``flat_w`` (0..1) bends the base normal toward the gaze axis: the iris is shaded like the flat disc
    it really is (behind the cornea), while the clear coat keeps the curved corneal normal."""
    # surface point in the texture frame (e_u = medial, e_v = up, e_g = gaze), mm
    r = surface_radius(theta) * 1e3
    st, ct = np.sin(theta), np.cos(theta)
    Pt = np.stack([r * st * np.cos(psi), r * st * np.sin(psi), r * ct], -1)
    du = 1.0 / n
    # derivatives along +u (columns) and +v (rows go down = -v)
    dPu = (np.roll(Pt, -1, 1) - np.roll(Pt, 1, 1)) / (2 * du)
    dPv = (np.roll(Pt, 1, 0) - np.roll(Pt, -1, 0)) / (2 * du)
    dhu = (np.roll(h_mm, -1, 1) - np.roll(h_mm, 1, 1)) / (2 * du)
    dhv = (np.roll(h_mm, 1, 0) - np.roll(h_mm, -1, 0)) / (2 * du)
    # outward normal of the base surface
    dr = surface_radius_deriv(theta) * 1e3
    d = np.stack([st * np.cos(psi), st * np.sin(psi), ct], -1)
    that = np.stack([ct * np.cos(psi), ct * np.sin(psi), -st], -1)
    N = r[..., None] * d - dr[..., None] * that
    N /= np.linalg.norm(N, axis=-1, keepdims=True)
    Nb = N
    if flat_w is not None:
        Nb = N * (1.0 - flat_w[..., None]) + np.array([0.0, 0.0, 1.0]) * flat_w[..., None]
        Nb = Nb / np.linalg.norm(Nb, axis=-1, keepdims=True)
    a = (dPu * dPu).sum(-1)
    b = (dPu * dPv).sum(-1)
    c = (dPv * dPv).sum(-1)
    det = a * c - b * b
    det = np.where(np.abs(det) < 1e-12, 1e-12, det)
    k1 = (c * dhu - b * dhv) / det
    k2 = (-b * dhu + a * dhv) / det
    grad = k1[..., None] * dPu + k2[..., None] * dPv
    nn = Nb - grad
    nn /= np.linalg.norm(nn, axis=-1, keepdims=True)
    T = dPu - (dPu * N).sum(-1, keepdims=True) * N
    T /= np.maximum(np.linalg.norm(T, axis=-1, keepdims=True), 1e-12)
    B = dPv - (dPv * N).sum(-1, keepdims=True) * N - (dPv * T).sum(-1, keepdims=True) * T
    B /= np.maximum(np.linalg.norm(B, axis=-1, keepdims=True), 1e-12)
    out = np.stack([(nn * T).sum(-1), (nn * B).sum(-1), (nn * N).sum(-1)], -1)
    return out


def make_textures(verbose=True):
    """Write textures/eyes_basecolor.png (and eyes_normal.png). Deterministic. Returns (A, paths)."""
    n = TEX_SIZE
    A = iris_albedo_from_photo(verbose=verbose)
    rng = np.random.default_rng(SEED)
    rho, psi = _texel_polar(n)
    theta = uv_theta(np.minimum(rho, 0.5))
    s_mm = surface_radius(theta) * np.sin(theta) * 1e3
    front = theta < THETA_IRIS + 0.25
    E = IRIS_R * 1e3

    iris_rgb, iris_h, meta = _iris_polar(A)
    scl_rgb, scl_h = _sclera(theta, psi, s_mm, rng, n)
    s_look = np.where(front, s_mm, IRIS_SMAX)
    irgb = _sample_polar(iris_rgb, s_look, psi, IRIS_SMAX)
    ih = _sample_polar(iris_h, s_look, psi, IRIS_SMAX)
    m = np.where(front, C.smoothstep(E - 0.08, E + 0.16, s_mm), 1.0)          # 0 iris .. 1 sclera
    rgb = irgb * (1 - m[..., None]) + scl_rgb * m[..., None]
    outside = rho > 0.5
    rgb[outside] = sclera_albedo()
    paths = [C.save_image(TEX_BASE, C.linear_to_srgb(rgb))]

    if USE_NORMAL_MAP:
        dip = -0.030 * np.exp(-0.5 * ((s_mm - (E + 0.12)) / 0.16) ** 2) * front
        h = ih * (1 - m) + scl_h * m + dip
        h[outside] = 0.0
        flat = np.where(front, 1.0 - C.smoothstep(E - 0.05, E + 0.30, s_mm), 0.0) * FLAT_IRIS
        nt = _normal_from_height(h, theta, psi, n, flat_w=flat)
        nt[outside] = (0.0, 0.0, 1.0)
        nt[rho > 0.485] = (0.0, 0.0, 1.0)          # back pole ring: flat
        paths.append(C.save_image(TEX_NORMAL, nt * 0.5 + 0.5))
    if verbose:
        print(f'[eyes] iris band albedo (linear) {np.round(A, 4)} = sRGB {np.round(C.linear_to_srgb(A) * 255)}; '
              f'collarette r {meta["collarette_mm_mean"]:.2f} mm; wrote {", ".join(p.name for p in paths)}')
    return A, paths


def ensure_textures():
    """Regenerate the textures on every build: deterministic and ~1 s. (An mtime cache against this file, the
    photo and the landmarks missed changes in common.py, so a warm rebuild could ship stale eye textures.)"""
    return make_textures()


# ----------------------------------------------------------------------------- Blender build
if C.HAVE_BPY:

    def material():
        return C.pbr_material(
            C.MAT_EYE, base_color_tex=TEX_BASE,
            normal_tex=TEX_NORMAL if USE_NORMAL_MAP else None, normal_strength=NORMAL_STRENGTH,
            roughness=ROUGHNESS, specular_level=SPECULAR_LEVEL, coat=COAT, coat_roughness=COAT_ROUGHNESS,
            vertex_color=SHADE_ATTR)

    def _remove_object(name):
        ob = bpy.data.objects.get(name)
        if ob is not None:
            me = ob.data if ob.type == 'MESH' else None
            bpy.data.objects.remove(ob, do_unlink=True)
            if me is not None and me.users == 0:
                bpy.data.meshes.remove(me)

    def build(collection=None) -> dict:
        """Create KM_Eye_L / KM_Eye_R in the current scene (no reset/camera/world changes)."""
        ensure_textures()
        sp = C.spec()
        mat = material()
        col = collection or bpy.context.scene.collection
        out = {}
        for side, name, bone in (('L', C.OBJ_EYE_L, C.BONE_EYE_L), ('R', C.OBJ_EYE_R, C.BONE_EYE_R)):
            _remove_object(name)
            if bpy.data.meshes.get(name) is not None and bpy.data.meshes[name].users == 0:
                bpy.data.meshes.remove(bpy.data.meshes[name])
            verts, normals, faces, uvs = mesh_arrays(side, sp)
            me = C.mesh_from_arrays(name, verts, faces, uvs=uvs, materials=[mat], smooth=True)
            me.normals_split_custom_set_from_vertices([tuple(v) for v in normals])
            # per-eye shading multiplied into the base colour (1 here; eye_extras.eye_occlusion writes each eye's own
            # lid occlusion relative to the shared occlusion texture)
            shade = me.color_attributes.new(name=SHADE_ATTR, type='FLOAT_COLOR', domain='POINT')
            shade.data.foreach_set('color', np.ones(len(verts) * 4, np.float32))
            ob = C.object_from_mesh(name, me, col)
            ob.location = tuple(float(v) for v in sp[f'eye_center_{side}'])
            ob.rotation_mode = 'XYZ'
            ob.rotation_euler = (0.0, 0.0, 0.0)
            ob.scale = (1.0, 1.0, 1.0)
            vg = ob.vertex_groups.new(name=bone)
            vg.add(list(range(len(verts))), 1.0, 'REPLACE')
            out[name] = ob
        bpy.context.view_layer.update()
        return out


# ----------------------------------------------------------------------------- verification
def _node_sharp(js: str):
    node = shutil.which('node') or '/opt/homebrew/bin/node'
    code = f"const sharp=require({json.dumps(_SHARP)});(async()=>{{{js}}})().catch(e=>{{console.error(e);process.exit(1)}});"
    subprocess.run([node, '-e', code], check=True)


def _check_geometry(objs, sp):
    """Asserts that renders would not catch. Returns a dict of measured numbers."""
    bpy.context.view_layer.update()
    res = {}
    for side, name in (('L', C.OBJ_EYE_L), ('R', C.OBJ_EYE_R)):
        ob = objs[name]
        me = ob.data
        mw = np.array(ob.matrix_world)
        c = np.asarray(sp[f'eye_center_{side}'])
        g = np.asarray(sp[f'gaze_{side}'])
        assert np.allclose(mw[:3, :3], np.eye(3), atol=1e-9), 'eye object must have identity rotation/scale'
        assert np.allclose(mw[:3, 3], c, atol=1e-6), 'eye origin must be the eye centre'
        co = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get('co', co)
        co = co.reshape(-1, 3)
        apex = co[0]
        assert np.allclose(apex, g * APEX, atol=1e-7), 'front pole must be the corneal apex'
        ax = co @ g
        trans = np.linalg.norm(co - ax[:, None] * g[None, :], axis=1)
        ring = 1 + (N_CORNEA_RINGS - 1) * SEGMENTS + np.arange(SEGMENTS)
        assert np.allclose(trans[ring], IRIS_R, atol=2e-7), 'iris-edge ring must sit at IRIS_RADIUS'
        uv = np.empty(len(me.loops) * 2)
        me.uv_layers.active.data.foreach_get('uv', uv)
        uv = uv.reshape(-1, 2)
        lv = np.empty(len(me.loops), np.int64)
        me.loops.foreach_get('vertex_index', lv)
        on_ring = np.isin(lv, ring)
        uv_r = np.hypot(uv[on_ring, 0] - 0.5, uv[on_ring, 1] - 0.5)
        assert np.allclose(uv_r, UV_IRIS, atol=1e-6), 'UV iris edge must be the same ring'
        # medial side of the texture (+u) must point toward the nose for both eyes
        med = medial_axis(side, sp)
        sel = on_ring & (uv[:, 0] > 0.5 + 0.9 * UV_IRIS)
        assert (co[lv[sel]] @ med).min() > 0, 'texture +u must be medial'
        me.calc_loop_triangles()
        ntri = len(me.loop_triangles)
        # outward faces (three.js culls back faces)
        fn = np.empty(len(me.polygons) * 3)
        me.polygons.foreach_get('normal', fn)
        fc = np.empty(len(me.polygons) * 3)
        me.polygons.foreach_get('center', fc)
        out_dot = (fn.reshape(-1, 3) * fc.reshape(-1, 3)).sum(1)
        assert out_dot.min() > 0, 'all faces must face outward'
        vg = ob.vertex_groups[0]
        assert vg.name == (C.BONE_EYE_L if side == 'L' else C.BONE_EYE_R)
        w = [v.groups[0].weight for v in me.vertices if len(v.groups) == 1]
        assert len(w) == len(me.vertices) and min(w) == 1.0
        uvp, _ = C.project(c + co[ring])
        cen, _ = C.project([c + g * float(surface_radius(THETA_IRIS) * math.cos(THETA_IRIS))])
        rpx = np.linalg.norm(uvp - cen[0], axis=1)
        res[side] = {'triangles': ntri, 'vertices': len(me.vertices), 'polygons': len(me.polygons),
                     'iris_ring_projected_radius_px': float(rpx.mean()),
                     'iris_ring_projected_centre_px': cen[0].tolist(),
                     'landmark_iris_radius_px': C.landmarks()[f'eye_{side}']['iris_radius'],
                     'landmark_iris_centre_px': C.landmarks()[f'eye_{side}']['iris_center']}
    return res


def _render_previews(objs, samples=64, quick=False):
    scene = bpy.context.scene
    PREVIEW.mkdir(parents=True, exist_ok=True)
    sp = C.spec()
    metrics = {'geometry': _check_geometry(objs, sp)}
    cam = C.photo_camera()
    C.cycles_settings(samples, transparent=True)
    C.setup_preview_world()
    scene.camera = cam

    # 1) eyes alone through the photo camera, composited on the photo
    full = PREVIEW / 'eyes_photo_cam.png'
    C.render_to(full, cam, (C.IMG_W, C.IMG_H))
    photo = C.photo()
    im = C.read_image(full)
    a = im[..., 3:4]
    comp = im[..., :3] * a + photo * (1 - a)
    C.save_png(PREVIEW / 'composite_full.png', comp)
    xx, yy = np.meshgrid(np.arange(C.IMG_W) + 0.5, np.arange(C.IMG_H) + 0.5)
    lid = np.maximum(lid_opening_alpha(xx, yy, 'R'), lid_opening_alpha(xx, yy, 'L'))[..., None] * a
    C.save_png(PREVIEW / 'composite_lidclip_full.png', im[..., :3] * lid + photo * (1 - lid))
    tool = C.ROOT / 'tools' / 'draw_landmarks.mjs'
    node = shutil.which('node') or '/opt/homebrew/bin/node'
    for src, dst in (('composite_full.png', 'composite_landmarks_x6.png'),
                     ('composite_lidclip_full.png', 'composite_lidclip_landmarks_x6.png')):
        subprocess.run([node, str(tool), str(PREVIEW / src), str(PREVIEW / dst), '470', '650', '230', '80', '6'],
                       check=True)

    # colour statistics: photo vs render. No extra blur: the photo is sharp at the pixel level (its
    # catchlight is a crisp 2x3 px block with sharpening halos), like Cycles' 1.5 px pixel filter.
    lin_r = C.srgb_to_linear(im[..., :3])
    lin_p = C.srgb_to_linear(photo)
    S = C.srgb_to_linear(np.array(SCLERA_SRGB) / 255.0)
    col = {}
    for side in ('R', 'L'):
        mp, mr = measure_eye(lin_p, side), measure_eye(lin_r, side)
        col[side] = {k: {'photo': np.asarray(mp[k]).tolist(), 'render': np.asarray(mr[k]).tolist()}
                     for k in ('band', 'floor', 'sclera', 'Q', 'veil_ratio')}
        col[side]['band_srgb'] = {'photo': np.round(C.linear_to_srgb(mp['band']) * 255).tolist(),
                                  'render': np.round(C.linear_to_srgb(mr['band']) * 255).tolist()}
        col[side]['sclera_srgb'] = {'photo': np.round(C.linear_to_srgb(mp['sclera']) * 255).tolist(),
                                    'render': np.round(C.linear_to_srgb(mr['sclera']) * 255).tolist()}
        col[side]['profile_lower_srgb'] = {
            'photo': [None if v is None else np.round(C.linear_to_srgb(np.array(v)) * 255).tolist()
                      for v in mp['profile_lower']],
            'render': [None if v is None else np.round(C.linear_to_srgb(np.array(v)) * 255).tolist()
                       for v in mr['profile_lower']]}
        # render sclera rescaled to the photo's sclera level -> what the iris would read at photo exposure
        k = (mp['sclera'] - mp['floor']) / np.maximum(mr['sclera'] - mr['floor'], 1e-6)
        col[side]['band_at_photo_exposure_srgb'] = np.round(
            C.linear_to_srgb((mr['band'] - mr['floor']) * k + mp['floor']) * 255).tolist()
    metrics['colour'] = col
    metrics['iris_albedo_band_linear'] = iris_albedo_from_photo().tolist()
    metrics['sclera_albedo_srgb'] = np.round(C.linear_to_srgb(sclera_albedo()) * 255).tolist()

    # 1b) the same view lit the way build_character.py lights the character: base colour x ENV_E_FRONT
    #     under the subject light (C.setup_subject_world). Coat/specular are not converted, so the corneal
    #     reflection is ~4-5x stronger relative to the diffuse than in 1). No lids here either.
    if hasattr(C, 'setup_subject_world') and hasattr(C, 'ENV_E_FRONT'):
        mat = objs[C.OBJ_EYE_L].material_slots[0].material
        tex = next(n for n in mat.node_tree.nodes if n.type == 'TEX_IMAGE' and n.image is not None
                   and n.image.colorspace_settings.name == 'sRGB')
        orig_img = tex.image
        conv = PREVIEW / '_basecolor_x_env_e_front.png'
        arr = C.read_image(C.tex_path(TEX_BASE))
        C.save_png(conv, C.linear_to_srgb(C.srgb_to_linear(arr[..., :3]) * np.asarray(C.ENV_E_FRONT)))
        tex.image = C.load_image(str(conv), 'sRGB')
        C.setup_subject_world()
        sub = PREVIEW / 'subject_eyes_photo_cam.png'
        C.render_to(sub, cam, (C.IMG_W, C.IMG_H))
        ims = C.read_image(sub)
        a_s = ims[..., 3:4]
        C.save_png(PREVIEW / 'subject_composite_full.png', ims[..., :3] * a_s + photo * (1 - a_s))
        subprocess.run([node, str(tool), str(PREVIEW / 'subject_composite_full.png'),
                        str(PREVIEW / 'subject_composite_landmarks_x6.png'), '470', '650', '230', '80', '6'],
                       check=True)
        os.remove(PREVIEW / 'subject_composite_full.png')
        lin_s = C.srgb_to_linear(ims[..., :3])
        cs = {}
        for side in ('R', 'L'):
            mp, ms = measure_eye(lin_p, side), measure_eye(lin_s, side)
            cs[side] = {k: {'photo': np.round(C.linear_to_srgb(np.asarray(mp[k])) * 255).tolist(),
                            'render': np.round(C.linear_to_srgb(np.asarray(ms[k])) * 255).tolist()}
                        for k in ('band', 'floor', 'sclera')}
            cs[side]['veil_ratio'] = {'photo': np.round(mp['veil_ratio'], 4).tolist(),
                                      'render': np.round(ms['veil_ratio'], 4).tolist()}
        metrics['colour_subject_pipeline_srgb'] = cs
        img_conv = tex.image
        tex.image = orig_img
        bpy.data.images.remove(img_conv)
        os.remove(conv)
        C.setup_preview_world()

    # 2) 6x border render of the eye strip, side by side with the photo
    if not quick:
        r = scene.render
        r.resolution_x, r.resolution_y = C.IMG_W * 6, C.IMG_H * 6
        x, y, w, h = 470, 650, 230, 80
        r.use_border, r.use_crop_to_border = True, True
        r.border_min_x, r.border_max_x = x / C.IMG_W, (x + w) / C.IMG_W
        r.border_min_y, r.border_max_y = 1 - (y + h) / C.IMG_H, 1 - y / C.IMG_H
        six = PREVIEW / 'eyes_x6_render.png'
        C.render_to(six)
        r.use_border = False
        r.resolution_x, r.resolution_y = C.IMG_W, C.IMG_H
        ph6 = PREVIEW / 'photo_x6.png'
        _node_sharp(f"await sharp({json.dumps(str(C.PHOTO))}).extract({{left:{x},top:{y},width:{w},height:{h}}})"
                    f".resize({w * 6},{h * 6},{{kernel:'lanczos3'}}).png().toFile({json.dumps(str(ph6))});")
        r6 = C.read_image(six)
        p6 = C.read_image(ph6)[..., :3]
        hh, ww = min(r6.shape[0], p6.shape[0]), min(r6.shape[1], p6.shape[1])
        r6, p6 = r6[:hh, :ww], p6[:hh, :ww]
        X6, Y6 = np.meshgrid(x + (np.arange(ww) + 0.5) / 6, y + (np.arange(hh) + 0.5) / 6)
        l6 = np.maximum(lid_opening_alpha(X6, Y6, 'R', 1 / 6), lid_opening_alpha(X6, Y6, 'L', 1 / 6))[..., None]
        a6 = r6[..., 3:4] * l6
        c6 = r6[..., :3] * a6 + p6 * (1 - a6)
        C.save_png(PREVIEW / 'composite_lidclip_x6.png', c6)
        sep = np.ones((6, ww, 3)) * 0.1
        C.save_png(PREVIEW / 'side_by_side_x6.png', np.concatenate([p6, sep, c6], 0))

    # 3) close-ups of the left eye under the sky (front, three-quarter, profile), on grey
    def closeup(fname, side, az_deg, el_deg=0.0, dist=0.075, res=(900, 600), bg=0.18):
        c = np.asarray(sp[f'eye_center_{side}'])
        g = np.asarray(sp[f'gaze_{side}'])
        xs_, ys_, _ = eye_frame(side, sp)
        lat = xs_ if side == 'L' else -xs_
        a, e_ = math.radians(az_deg), math.radians(el_deg)
        d = (g * math.cos(a) + lat * math.sin(a)) * math.cos(e_) + ys_ * math.sin(e_)
        camc = C.look_camera('KM eyes closeup', c + d * dist, c + g * 0.004, lens=65.0)
        C.render_to(PREVIEW / fname, camc, res)
        im2 = C.read_image(PREVIEW / fname)
        a2 = im2[..., 3:4]
        out_ = im2[..., :3] * a2 + bg * (1 - a2)
        C.save_png(PREVIEW / fname, out_)
        return out_

    closeup('closeup_front_sky.png', 'L', 0.0)
    closeup('closeup_34_sky.png', 'L', 40.0, 8.0)
    closeup('closeup_profile_sky.png', 'L', 90.0, 0.0, dist=0.06)
    # neutral light: uniform white world (no ground) -> the albedo plus a uniform ~4 % coat veil
    ground = bpy.data.objects.get('KM preview ground')
    if ground is not None:
        ground.hide_render = True
    sky_world = scene.world
    ww = bpy.data.worlds.new('KM eyes white')
    ww.use_nodes = True
    ww.node_tree.nodes['Background'].inputs['Color'].default_value = (1.0, 1.0, 1.0, 1.0)
    ww.node_tree.nodes['Background'].inputs['Strength'].default_value = 1.0
    scene.world = ww
    closeup('closeup_front_neutral.png', 'L', 0.0, bg=0.5)
    # raking light (relief + limbal dip), both eyes: black world, small sun 75 deg from the gaze, from above-lateral
    bw0 = bpy.data.worlds.new('KM eyes black0')
    scene.world = bw0
    from mathutils import Vector
    rak = []
    for side in ('R', 'L'):
        g = np.asarray(sp[f'gaze_{side}'])
        xs_, ys_, _ = eye_frame(side, sp)
        lat = xs_ if side == 'L' else -xs_
        to_light = g * math.cos(math.radians(75)) + (ys_ * 0.8 + lat * 0.6) * math.sin(math.radians(75))
        ld = bpy.data.lights.new('KM eyes rake', 'SUN')
        ld.energy = 4.0
        ld.angle = math.radians(0.5)
        lo_ = bpy.data.objects.new('KM eyes rake', ld)
        scene.collection.objects.link(lo_)
        lo_.rotation_euler = Vector(tuple(-to_light)).to_track_quat('-Z', 'Y').to_euler()
        rak.append(closeup(f'_rake_{side}.png', side, 0.0, res=(600, 600), bg=0.05))
        bpy.data.objects.remove(lo_)
        bpy.data.lights.remove(ld)
        os.remove(PREVIEW / f'_rake_{side}.png')
    C.save_png(PREVIEW / 'closeup_raking_R_L.png', np.concatenate([rak[0], np.full((600, 8, 3), 0.3), rak[1]], 1))
    scene.world = sky_world
    bpy.data.worlds.remove(ww)
    bpy.data.worlds.remove(bw0)
    if ground is not None:
        ground.hide_render = False

    # 4) iris ID render: measured projected iris centre and area-equivalent radius in photo pixels
    idm = bpy.data.materials.new('KM eyes iris id')
    idm.use_nodes = True
    nt = idm.node_tree
    nt.nodes.clear()
    o = nt.nodes.new('ShaderNodeOutputMaterial')
    em = nt.nodes.new('ShaderNodeEmission')
    uvn = nt.nodes.new('ShaderNodeUVMap')
    sub = nt.nodes.new('ShaderNodeVectorMath'); sub.operation = 'SUBTRACT'
    sub.inputs[1].default_value = (0.5, 0.5, 0.0)
    ln = nt.nodes.new('ShaderNodeVectorMath'); ln.operation = 'LENGTH'
    lt = nt.nodes.new('ShaderNodeMath'); lt.operation = 'LESS_THAN'; lt.inputs[1].default_value = UV_IRIS
    nt.links.new(uvn.outputs['UV'], sub.inputs[0])
    nt.links.new(sub.outputs['Vector'], ln.inputs[0])
    nt.links.new(ln.outputs['Value'], lt.inputs[0])
    nt.links.new(lt.outputs[0], em.inputs['Strength'])
    em.inputs['Color'].default_value = (1, 1, 1, 1)
    nt.links.new(em.outputs['Emission'], o.inputs['Surface'])
    saved = {n_: [s.material for s in objs[n_].material_slots] for n_ in objs}
    for n_ in objs:
        objs[n_].material_slots[0].material = idm
    world = scene.world
    bw = bpy.data.worlds.new('KM eyes black')
    scene.world = bw
    scene.cycles.samples = 128
    scene.cycles.use_denoising = False
    scene.cycles.use_adaptive_sampling = False
    idp = PREVIEW / '_iris_id.png'
    C.render_to(idp, cam, (C.IMG_W, C.IMG_H))
    idi = C.read_image(idp)
    os.remove(idp)
    m_ = C.srgb_to_linear(idi[..., 0])            # emission 1.0 -> exactly 1 in linear
    meas = {}
    for side in ('R', 'L'):
        ys, xs = eye_window(side)
        mm = np.clip(m_[ys, xs], 0.0, 1.0)
        Y, X = np.mgrid[ys, xs].astype(np.float64) + 0.5
        area = mm.sum()
        e = C.landmarks()[f'eye_{side}']
        circ = np.clip(e['iris_radius'] - np.hypot(X - e['iris_center'][0], Y - e['iris_center'][1]) + 0.5, 0, 1)
        lidm = lid_opening_alpha(X, Y, side)
        cov = (a[ys, xs, 0] * lidm).sum() / lidm.sum()
        meas[side] = {'centroid_px': [float((mm * X).sum() / area), float((mm * Y).sum() / area)],
                      'equiv_radius_px': float(math.sqrt(area / math.pi)),
                      'landmark_centre_px': e['iris_center'],
                      'landmark_radius_px': e['iris_radius'],
                      'iou_vs_landmark_circle': float(np.minimum(mm, circ).sum() / np.maximum(mm, circ).sum()),
                      'lid_opening_px': float(lidm.sum()),
                      'lid_opening_covered_by_eyeball': float(cov),
                      'lid_opening_uncovered_px': float(((1 - a[ys, xs, 0]) * lidm).sum())}
    metrics['iris_render_measure'] = meas
    for n_ in objs:
        objs[n_].material_slots[0].material = saved[n_][0]
    scene.world = world
    bpy.data.worlds.remove(bw)
    bpy.data.materials.remove(idm)

    (PREVIEW / 'metrics.json').write_text(json.dumps(metrics, indent=1, default=lambda o: np.asarray(o).tolist()))
    return metrics


def _main(argv):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--samples', type=int, default=64)
    ap.add_argument('--quick', action='store_true', help='skip the 6x render')
    ap.add_argument('--no-render', action='store_true')
    args = ap.parse_args(argv)
    C.reset_scene()
    make_textures()
    objs = build()
    if args.no_render:
        print(json.dumps(_check_geometry(objs, C.spec()), indent=1))
        return
    m = _render_previews(objs, samples=args.samples, quick=args.quick)
    print(json.dumps(m, indent=1, default=lambda o: np.asarray(o).tolist()))


if __name__ == '__main__':
    if C.HAVE_BPY:
        _main(sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else [])
    else:
        print(json.dumps({k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in eye_info().items()
                          if not callable(v)}, indent=1))
