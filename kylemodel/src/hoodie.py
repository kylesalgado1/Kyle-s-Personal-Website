"""Clothing for the Kyle character: hoodie (body, sleeves, collapsed hood), tee, drawstrings, metal.

Objects (character frame, metres, Z up, Kyle faces -Y):
    KM_Hoodie  body + sleeves: implicit surface (torso superellipse loft + shoulder height field +
               round-cone sleeves, smooth unions, soft folds, dropped-shoulder seam grooves, a
               neckline crater under the hood) -> naive surface nets (5 mm) -> smoothed/projected
               -> decimated, smart-UV at world scale; collapsed hood: parametric sweep of a
               per-angle profile around the neck (see Hood.profiles: inner wall hanging straight
               down from the lip at the sides = a dark slot by the neck, rounded opening edge,
               U-shaped side cavity under the outer roll's overhanging inner edge, outer roll,
               curled landing on the body; at the front the opening edge turns over onto the flap,
               which carries the drawstring channel bulge and a resolved stitch groove 21 mm from
               the edge; V overlap); ribbed hem + cuff bands. Material 'Hoodie fleece' (double sided).
    KM_Tee     black crew-neck tee: ribbed collar hugging the neck (photo neckline = the skin/tee
               luminance edge, ray-cast onto the neck that is really there) + a bib on the skin floor
               that dives under the hoodie. On Kyle's left (photo x > 646) the photo shows the hood
               lining against the skin: the hood lip rises to the skin line there and the collar
               drops 10 mm out of sight. On Kyle's right the collar climbs the side of the neck like
               the photo's black band (TEE_NECK_R_PX). Material 'Tee'.
    KM_Cords   two braided round drawstrings (6 mm), from the eyelets along centrelines traced in the
               photo (CORD_PX: gentle S-bends), tapering into a crimp that the aglet caps; diamond-braid
               texture with holes at the crossings (cord_braid_height).
    KM_Metal   two eyelets (11 mm OD, 7.2 mm hole) + two aglets on the photo's bright metal (~17 x 3.9 mm).
               One material; the per-vertex F0 (COLOR_0 'metal_f0') carries the thin highlights (aglet
               line, eyelet crescent), the occlusion map keeps the rest dark (reflection occlusion).

Occlusion map (OCC_ATLAS, textures/hoodie_occlusion.png): three.js lights the character with an IBL only, so a glTF
occlusion texture carries what it cannot do: the fleece's shading where the photo sees it (FleeceShade: the photo's own
highlights, creases, dark interior and shadow side, relative to what three.js's IBL already does for that normal and
view; a geometric model elsewhere on the hood, Hood.shade), the cords' shadow at the eyelets and the metal's reflection
occlusion. The fleece's albedo and specular carry FLEECE_HEADROOM, so the map brightens as well as darkens it (the
unshaded fleece is 1 / FLEECE_HEADROOM). Regions: the body's own UV layout (BODY_SHADE_PX square, per texel), one texel
per vertex of the hood / cord / metal grids, a constant block for the rib bands (a second UV map 'UVShade' on the fleece
and the cords; the metal's only UV map).

Fitting: the photo's hood-opening edges and hood/body seam are ray-cast onto the 3D surfaces;
a final row-wise lateral snap in camera space (SilhouetteWarp) matches the traced outline
(pre-snap residuals ~6 px mean). If head.py's KM_Head is already in the scene (build_character
order), the tee collar, the hood lip and the hood clearance follow max(nominal ellipses, actual neck),
and the collar may follow the photo below NECK_BASE (the real neck continues down).

Light units: fleece, tee and cord albedos are calibrated under C.setup_preview_world()
(CALIBRATED_UNDER = 'environment'; build_character converts them). The metal is a physical F0
calibrated under the subject light and flagged km_subject_converted (build_character skips it).

Run standalone (builds head.py as occluder when importable, renders previews/hoodie/ under the subject
light, with a head-visible photo-camera render when textures/head_basecolor.png exists):
    Blender -b --factory-startup --python src/hoodie.py -- [--samples 64] [--quick] [--no-views] [--no-head]

Everything is deterministic (seeded noise, no randomness in the geometry).
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

try:
    import bpy  # noqa: F401
    from mathutils.bvhtree import BVHTree
    HAVE_BPY = True
except ImportError:  # numpy-only use (texture generation, analysis)
    HAVE_BPY = False

PREFIX = 'hoodie'
OUT_DIR = C.PREVIEW_DIR / 'hoodie'
CALIBRATED_UNDER = 'environment'     # albedos fitted with C.setup_preview_world() (see build_character.py)

# ============================================================================ parameters
TILE_M = 0.15            # fleece texture: one UV unit = 15 cm of fabric
VOXEL = 0.005            # implicit-surface grid for body + sleeves
GRID_MIN = np.array([-0.38, -0.21, 0.80])
GRID_MAX = np.array([0.38, 0.25, 1.60])
BODY_TRIS = 19500        # decimation target for body + sleeves

YAW_DEG = 6.0                         # torso turn: Kyle's left (+X) shoulder back
ARM_BLEND_W = 0.008                   # sleeve/torso skinning blend width (sigmoid over torso-minus-sleeve distance)
ARM_BLEND_SMOOTH = 40                 # graph-Laplacian passes over the body mesh that spread that split (0 = off)
YAW_PIVOT = np.array([0.0, 0.03])

HEM_Z = 0.98

# torso cross-sections (local, un-yawed frame): z, half width, front y, back y, superellipse n
T_Z = [0.95, 0.98, 1.000, 1.040, 1.060, 1.100, 1.200, 1.300, 1.380, 1.430, 1.480, 1.560]
T_A = [0.166, 0.167, 0.168, 0.170, 0.175, 0.182, 0.189, 0.190, 0.193, 0.200, 0.196, 0.172]
T_YF = [-0.095, -0.096, -0.097, -0.099, -0.104, -0.115, -0.121, -0.120, -0.108, -0.092, -0.075, -0.055]
T_YB = [0.091, 0.092, 0.093, 0.095, 0.098, 0.102, 0.106, 0.112, 0.115, 0.112, 0.104, 0.092]
T_N = [2.3, 2.3, 2.3, 2.3, 2.5, 2.6, 2.7, 2.7, 2.6, 2.5, 2.4, 2.3]

# shoulder line / top of the torso (character frame): height along |x - 0.006| at the ridge,
# falling off quadratically to the front / back of the ridge (photo: the hood meets the
# shoulder at |x| ~0.145, z ~1.489).
# Round 11 (2026-12-02, "my left arm the shoulder is choppy"): Kyle's left shoulder was fitted to a hand trace that cut
# straight across the bush behind it (landmarks outline_L, up to 50 px outside the fleece), so it stood ~1-2 cm too high
# and the occlusion bake projected the bush and the road onto its crest (dark blotches in a pale band). With the
# re-traced outline the ridge on the photo camera's tangent plane runs (0.159, 1.469), (0.180, 1.458), (0.195, 1.447),
# (0.206, 1.436), (0.220, 1.415): HS_Z and the first sleeve cone of Kyle's left are lowered to it (pre-warp outline
# within -8..+6 px of the trace over rows 1010-1170, build/verify/r11/tools/warp_probe.py), and both lower sleeves
# widened toward the re-traced sleeve edges (the old trace ran 10-28 px inside them).
HS_X = [0.00, 0.05, 0.09, 0.12, 0.15, 0.175, 0.20, 0.225, 0.25, 0.28, 0.34]
HS_Z = [1.490, 1.492, 1.493, 1.489, 1.474, 1.452, 1.436, 1.418, 1.396, 1.355, 1.26]   # Kyle's left (round 11)
HS_Z_R = [1.490, 1.492, 1.493, 1.490, 1.482, 1.469, 1.452, 1.434, 1.410, 1.365, 1.26]   # Kyle's right
Y_RIDGE = 0.015
K_FRONT = 6.0
K_BACK = 3.6

# sleeves (local frame): chains of round cones (point, radius) per side; sgn -1 = Kyle's right
# (round 11: the lower cones of both sides moved out / up to the re-traced sleeve edges, Kyle's left top cone lower)
SLEEVES = {
    -1: [((-0.180, 0.024, 1.394), 0.066), ((-0.242, 0.048, 1.165), 0.068),
         ((-0.232, 0.006, 0.940), 0.055), ((-0.224, 0.000, 0.873), 0.042)],
    +1: [((0.168, 0.024, 1.390), 0.062), ((0.229, 0.048, 1.165), 0.064),
         ((0.218, 0.006, 0.940), 0.053), ((0.210, 0.000, 0.873), 0.041)],
}

# skin / tee floor around the neck (character frame, around the hood axis):
# z at the neck surface and slope dz/dr going outward
SK_PHI = [-180, -150, -120, -90, -60, -30, 0, 30, 60, 90, 120, 150, 180]
SK_Z0 = [1.492, 1.492, 1.490, 1.486, 1.474, 1.459, 1.452, 1.459, 1.474, 1.486, 1.490, 1.492, 1.492]
SK_SLOPE = [0.70, 0.60, 0.45, 0.30, 0.55, 1.00, 1.25, 1.00, 0.55, 0.30, 0.45, 0.60, 0.70]
TEE_ROWS = 17
TEE_TOP_MIN = 0.0045      # collar top >= NECK_BASE z + this (the neck mesh may end +-3 mm around it)
TEE_TOP_MIN_HEAD = -0.006  # ... relaxed to this when head.py's neck is in the scene and reaches lower
# Kyle's right (photo left): the black collar rises up the side of the neck between the hood and the skin
# (photo: a 10-20 px dark band, tee-coloured, beside the neck at rows 955-1000). Its skin edge (luminance 60 between
# the band and the skin, per row), prepended to neck.tee_neckline for the collar top:
TEE_NECK_R_PX = [(444.0, 960.0), (447.0, 970.0), (452.0, 980.0), (458.5, 990.0)]
# Kyle's left (photo right): from this photo column outward the hood lining meets the neck skin directly
# (no tee visible, photo x 650-700, rows 1010-1046); the collar drops under the hood there and the hood
# lip rises to the skin line
LINING_L_X0 = 646.0
TEE_DROP_L = 0.010
# neckline crater cut into the body (radius from the hood axis) -- covered by the hood
K_R = [0.088, 0.090, 0.096, 0.100, 0.097, 0.090, 0.084, 0.090, 0.097, 0.100, 0.096, 0.090, 0.088]

# tee collar top (where the rib meets the skin) away from the photo-visible front
TEE_BACK_PHI = [-180, -150, -120, -100, 100, 120, 150, 180]
TEE_BACK_Z = [1.497, 1.496, 1.493, 1.490, 1.490, 1.493, 1.496, 1.497]

# hood: per-angle design tables (phi in degrees, 0 = front, +90 = Kyle's left / +X)
H_PHI = [-180, -155, -130, -110, -95, -80, -65, -50, -35, -20, -8, 0, 8, 20, 35, 50, 65, 80, 95, 110, 130, 155, 180]
# lip gap from the neck surface (front of the flaps / tongue)
H_GAP = [0.016, 0.018, 0.024, 0.028, 0.030, 0.029, 0.025, 0.021, 0.020, 0.022, 0.024, 0.024, 0.024, 0.022, 0.015, 0.009, 0.010, 0.013, 0.018, 0.020, 0.020, 0.017, 0.016]
# lip (tongue top) height beyond the photo-traced V edges: (phi, z) design knots
H_LIP_SIDE = [(-180, 1.512), (-155, 1.522), (-130, 1.536), (-112, 1.542), (-95, 1.546), (-80, 1.540), (-66, 1.528),
              (64, 1.505), (80, 1.516), (95, 1.527), (112, 1.531), (130, 1.533), (155, 1.521), (180, 1.512)]
# landing: front from the photo seam line (ray-cast onto the body), sides by a vertical march at
# radius H_LAND_R, back by a horizontal march at height H_LAND_Z
H_LAND_R = [0.105, 0.110, 0.125, 0.140, 0.147, 0.144, 0.128, 0.110, 0.100, 0.095, 0.090, 0.088, 0.090, 0.095, 0.100, 0.110, 0.125, 0.138, 0.139, 0.136, 0.125, 0.110, 0.105]
# arch (outer wall top): extra radius beyond the lip, height relative to the lip
H_ARCH_DR = [0.040, 0.040, 0.038, 0.035, 0.033, 0.030, 0.024, 0.016, 0.010, 0.009, 0.008, 0.008, 0.008, 0.009, 0.010, 0.016, 0.026, 0.036, 0.041, 0.042, 0.040, 0.040, 0.040]
H_ARCH_Z = [1.524, 1.536, 1.549, 1.553, 1.552, None, None, None, None, None, None, None, None, None, None, None, None, None, 1.546, 1.547, 1.545, 1.535, 1.524]
H_ARCH_DZ = [0.0, 0.0, 0.0, 0.0, 0.0, 0.008, 0.004, 0.0, -0.003, -0.003, -0.003, -0.003, -0.003, -0.003, -0.003, 0.0, 0.004, 0.008, 0.0, 0.0, 0.0, 0.0, 0.0]
# trench (hood cavity) depth between the tongue and the arch
H_TRENCH = [0.004, 0.006, 0.011, 0.013, 0.013, 0.011, 0.006, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.006, 0.012, 0.014, 0.014, 0.011, 0.006, 0.004]
# the arch top leans in over the trench by this much (narrow, shaded cavity mouth; outer bulge unchanged)
H_OVER = [0.0, 0.002, 0.005, 0.008, 0.008, 0.006, 0.002, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.002, 0.006, 0.009, 0.009, 0.005, 0.002, 0.0]
# outward bulge of the outer wall between the arch and the landing
H_BULGE = [0.030, 0.028, 0.022, 0.012, 0.008, 0.009, 0.010, 0.010, 0.009, 0.007, 0.006, 0.006, 0.006, 0.007, 0.009, 0.010, 0.010, 0.009, 0.008, 0.012, 0.022, 0.028, 0.030]
# landing height on the body (front from the photo's hood/body seam, back = bag on the upper back)
H_LAND_Z = [1.350, 1.372, 1.420, 1.462, 1.478, 1.478, 1.470, 1.460, 1.448, 1.437, 1.431, 1.429, 1.431, 1.437, 1.448, 1.460, 1.470, 1.478, 1.478, 1.462, 1.420, 1.372, 1.350]
# lip roundness (size of the folded edge)
H_LIPW = [0.016, 0.016, 0.015, 0.014, 0.014, 0.014, 0.013, 0.013, 0.013, 0.0125, 0.012, 0.012, 0.012, 0.0125, 0.013, 0.013, 0.013, 0.014, 0.014, 0.014, 0.015, 0.016, 0.016]

N_PHI_HOOD = 144
HOOD_SLOT = 1.0          # 1: inner wall hangs straight down from the lip at |phi| > 50 (dark slot by the neck)
HOOD_STITCH_FROM_LIP = 0.021   # drawstring channel stitch line, measured from the lip along the outer face
HOOD_CHAN_AMP = 0.0035         # extra channel (drawstring tunnel) bulge between the lip and the stitch line
                               # (the rolled edge itself is in the profile: Li-Lp-Lo, H_LIPW wide)
HOOD_GROOVE_DEPTH = 0.0018     # stitch groove
HOOD_GROOVE_W = 0.0015
HOOD_STITCH_DENSITY = 3.0      # row crowding around the stitch line
# profile control points: P0 inner bottom, Li inner shoulder, Lp lip top, Lo outer shoulder, B cavity bottom,
# Ai inner (overhanging) edge of the outer roll, A0 roll top, P5 outer bulge, P6-P8 curled landing on the body.
# At the front (no cavity) Lo, B, Ai lie on the flap's roof between the lip and A0.
HOOD_LIP_PT = 2
HOOD_ARCH_PT = 6
HOOD_BULGE_PT = 7
HOOD_STITCH_SEG = 6                                  # A0 -> P5 carries the stitch line at the front
HOOD_SEG_COUNTS = [4, 3, 3, 3, 3, 3, 10, 7, 2, 2]   # profile samples per control-point segment
HOOD_ROLL_W = 0.014                                  # thickness of the outer roll at the sides
HOOD_PHI_DENSITY = 0.55   # d(phi)/du at the front relative to uniform (denser sampling at the V)

# colours (sRGB 0..1); albedos are calibrated against the photo with C.setup_preview_world()
HOODIE_ALBEDO_SRGB = (0.2581, 0.1821, 0.1767)
TEE_ALBEDO_SRGB = (0.138, 0.111, 0.121)    # was (0.165, 0.125, 0.125): matched to the photo's tee pixels (lum < 21), not masks/tee.png
CORD_ALBEDO_SRGB = (0.345, 0.231, 0.210)    # +5% sRGB (~+10% linear) for the photo's cord/fleece contrast
METAL_LINEAR = (0.66, 0.62, 0.56)        # (unused since the per-part F0 below; kept for reference)
# Metal is NOT environment-calibrated: its base colour is a physical F0, calibrated against the photo under the
# SUBJECT light (C.setup_subject_world). The material is flagged km_subject_converted so build_character leaves
# it alone. One material, two parts through a vertex-colour multiply (glTF COLOR_0): polished aglets, dull eyelets.
# v2: the reflection occlusion (OCC_ATLAS) sets the brightness pattern; F0 is the metal's colour at full reflection.
# Photo: aglet highlight (206, 192, 195) over a body (85, 68, 71); eyelet crescent (171, 154, 154) over (85, 68, 66).
# (v1: aglet F0 0.64 rendered as white blocks in three.js, eyelet F0 0.065 as pale cool rings)
METAL_AGLET_F0 = (1.0, 0.93, 0.92)
METAL_EYELET_F0 = (0.84, 0.64, 0.58)
METAL_ROUGHNESS = 0.10
# aglets: the photo's bright metal, fitted centrelines (luminance-weighted centre per row, 7 px wide; landmarks.json
# aglet_* start ~11 px higher, on the dark cord crimp)
AGLET_PX = {'R': [(488.2, 1351.5), (491.2, 1385.5)], 'L': [(627.7, 1359.5), (627.4, 1393.5)]}
AGLET_R = 0.00195                 # photo: 7-7.5 px wide at ~2.0 px/mm
AGLET_SIDES = 64
EYELET_R_IN, EYELET_R_OUT = 0.0036, 0.0055      # photo: ring outer radius ~11 px, hole ~7.5 px (the 6 mm cord fits)
EYELET_SEGS, EYELET_PROF = 48, 12
CORD_CRIMP_R = 0.0018
CORD_R = 0.0030                  # 6 mm drawstring (photo: 12 px)
CORD_SIDES = 12
CORD_OCC_EYELET = 0.45           # occlusion of the cord inside / just out of the eyelet ...
CORD_OCC_S = (0.006, 0.016)      # ... rising to 1 over this arc length (m) from its start 4 mm under the fabric
# braid texture (v2; v1 was 128x256 with soft relief and 0.45 + 0.85 h shading: L p10/p90 28/39 vs the photo's 24/46)
CORD_TEX = (256, 512)            # texels around x along
CORD_TILE_MM = 20.0              # one texture tile along the cord
CORD_CIRC_MM = math.pi * 2000.0 * CORD_R
CORD_STRANDS = 8                 # yarns per direction (photo: ~3 holes across the visible cord)
CORD_REPEATS = 4                 # lattice cells per tile along the cord (5 mm: the over/under pattern repeats every
                                 # 2.5 mm, photo: rows of holes every ~4.5 px; v1 had 1.25 mm, too fine to survive filtering)
CORD_RELIEF_MM = 0.70            # yarn relief for the normal map
CORD_SHADE_FLOOR = 0.02          # basecolor = albedo * k * (floor + h^gamma)
CORD_SHADE_GAMMA = 1.8
CORD_SHADE_MEAN = 0.9127         # mean shade factor of the v1 texture (keeps the calibrated cord colour)
# cord centrelines traced in the photo (vertically smoothed luminance, 12 px band matched filter, smoothed; the
# landmarks.json cord_* polylines follow the cords' edges, 2-6 px off centre, and miss their gentle S-bends)
CORD_PX = {'R': [(485.8, 1082), (486.5, 1094), (487.2, 1106), (487.6, 1118), (487.9, 1130), (488.2, 1142),
                 (488.5, 1154), (488.8, 1166), (489.2, 1178), (489.6, 1190), (490.0, 1202), (490.4, 1214),
                 (490.5, 1226), (490.2, 1238), (489.6, 1250), (488.8, 1262), (487.9, 1274), (486.9, 1286),
                 (486.0, 1298), (485.4, 1310), (485.3, 1322), (485.6, 1334), (485.7, 1338)],
           'L': [(639.9, 1106), (638.9, 1118), (637.8, 1130), (636.9, 1142), (635.9, 1154), (634.8, 1166),
                 (633.4, 1178), (632.0, 1190), (630.9, 1202), (630.0, 1214), (629.4, 1226), (629.0, 1238),
                 (629.0, 1250), (629.0, 1262), (628.9, 1274), (628.5, 1286), (628.0, 1298), (627.5, 1310),
                 (627.2, 1322), (627.0, 1334), (627.0, 1346), (627.0, 1348)]}
# three.js lights the character with an IBL only: no cast shadows and no occlusion of reflections. A glTF occlusion
# map (OCC_ATLAS: one texel per vertex of the hood, cord and metal grids, white elsewhere) carries what it cannot do:
# - metal: reflection occlusion. In the photo the aglets reflect the dark hoodie and the photographer (body ~L 70)
#   with one thin highlight line, the eyelets a thin crescent of sky on their upper outer edge; the IBL alone mirrors
#   bright sky everywhere (white aglets). three.js multiplies the reflection by computeSpecularOcclusion(ao), which
#   also removes the Fresnel rim at grazing angles.
OCC_ATLAS = 'hoodie_occlusion.png'
OCC_W, OCC_H, OCC_GUTTER = 1536, 1056, 8     # body shade region (BODY_SHADE_PX) on the left, the others on the right
#   The thin highlights are in the per-vertex F0 (COLOR_0 'metal_f0': exact interpolation, no texture filtering,
#   ~1.5 px wide), the occlusion map is wide around them (it only has to keep the rest dark, incl. the Fresnel rim).
AGLET_OCC_BODY = 0.10            # reflection occlusion away from the camera-facing half (the silhouette edges)
AGLET_OCC_SIGMA_DEG = 34.0       # ... open around the highlight
AGLET_OCC_CAP = 0.06             # ends (the crimp and the rounded tip)
AGLET_HL_DEG = 6.0               # highlight line: normal turned this far from the camera toward Kyle's right
AGLET_HL_SIGMA_DEG = 11.0        # its width in F0 (photo: FWHM ~2 px of a 7 px aglet)
AGLET_F0_BODY = 0.20             # F0 scale beside the line (photo: body ~L 70 around a ~L 230 line)
EYELET_OCC_BODY = 0.12
EYELET_OCC_OUT = (-0.05, 0.35)   # open region: the outer half of the ring's upper arc
EYELET_OCC_ARC = (0.0, 0.45)
EYELET_HL_OUT = (0.20, 0.55)     # crescent (F0): on the outer rounded edge (normal . outward radial)
EYELET_HL_ARC = (0.25, 0.70)     # ... of the upper arc (radial . up: from ~10:30 to 1:30)
EYELET_F0_BODY = 0.45
EYELET_TILT_MAX_DEG = 20.0       # eyelet axis turned toward the camera by up to this (see eyelet_axis)
# - hood: the inner wall below the lip and the side cavity under the outer roll are in the head's shadow in the photo
#   (photo L 4-16 in the slot beside the neck and the upper left interior, 15-28 lower; the render showed 18-40).
#   Multipliers on top of the vertex AO, (Kyle's right, Kyle's left):
HOOD_SHADE_PHI = (38.0, 62.0)    # |phi| ramp: none at the front V, full at the sides and back
HOOD_SHADE_INNER_S = (0.006, -0.012)    # inner wall: from 6 mm over the lip to 12 mm down its inner face
HOOD_SHADE_INNER = (0.50, 0.45)
HOOD_SHADE_CAV = (0.40, 0.20)    # cavity bottom (B) between the tongue and the outer roll
HOOD_SHADE_CAV_W = 3.0           # rows
HOOD_SHADE_CAV_ROW = 14.0        # (fitted to photo / render ratios on the visible hood; used where the photo has no say)
#   (these geometric multipliers are used where the photo camera does not see the hood: see FLEECE_*)
#
# Fleece shading from the photo (v3). Where the photo camera sees the fleece (hood and body), the photo's own large-scale
# shading decides: the fleece's relative shade there is rel = c * photo luminance / U, where U is what three.js renders
# for that point WITHOUT the occlusion map (its image-based light: the subject light's irradiance for the normal, the
# DFG-LUT specular of a roughness-0.9 dielectric for normal and view, the vertex AO; FleeceIBL, checked against browser
# captures with the material's parts switched off: irradiance within 1 %, the whole response within 1-2 % median) and
# c keeps the fleece body (photo rows >= 1130, where the web calibration fits the fleece gain) at its former mean. At the
# photo framing the fleece then renders c x the photo: the hood rims' and shoulders' sky-lit highlights, the creases and
# the shadowed lining on Kyle's left come from the photo. A glTF occlusion map can only darken, so the fleece's albedo
# and specular are raised by FLEECE_HEADROOM and the occlusion map carries rel / FLEECE_HEADROOM everywhere on the
# fleece (1 / headroom = the former look): the photo can brighten the fleece up to FLEECE_HEADROOM x its former level.
# NOTE three.js lights the character with an image-based light only, which the occlusion map scales (diffuse and
# specular); a punctual light added to the viewer would light the fleece at FLEECE_HEADROOM x its albedo.
# Unseen fleece (the back, under the arms, behind the hair) fades to the former look (body: 1; hood: Hood.shade).
FLEECE_HEADROOM = 3.5
FLEECE_REL_FLOOR = 0.12          # darkest relative shade (the hood's slot beside the neck: photo L 4-16)
FLEECE_PHOTO_SIGMA = 2.0         # px: the photo's luminance, smoothed within the fleece pixels
FLEECE_PHOTO_MIN_W = 0.3         # least photo support (smoothed fleece-pixel fraction) for the photo to decide
FLEECE_PHOTO_RIM_PX = 3          # round 11: fleece pixels within this (4-connected steps) of the photo's background are
                                 # left out: the outline's few px mix the fleece with what is behind it (the bush and
                                 # the road behind Kyle's left shoulder baked in as dark / pale blotches)
FLEECE_FACING = (0.20, 0.45)     # body: n.v ramp: the photo's say fades out toward its silhouettes, where one pixel
                                 # covers a stretch of surface and the fleece's rim sheen is view-dependent (baked, it
                                 # showed as bright stripes on the arms' sides from 60-90 deg)
HOOD_FACING = (0.05, 0.25)       # hood: small, curved, its grazing parts are seen (a wider ramp handed the rims' lit
                                 # tops to the geometric cavity model: rim p95 -10 levels)
HOOD_VIS_TOL = 0.004             # hood: a point counts as seen when the camera ray's first hit is within this (m): where
                                 # the rolled lip is seen edge-on the ray meets the fold's other sheet a few mm off,
                                 # yet the rasterizer shows a sliver of it (a 1 px bright line inside the hood on Kyle's
                                 # left, y ~976, from the unseen-side values)
# Fleece chroma (round 7, 2026-12-01: "fix the shadow on the right shoulder"). The shade above is a scalar (one
# glTF occlusion channel), so it fixes the fleece's luminance only; its COLOUR is whatever the subject light's IBL
# makes of the normal. On the upper right shoulder (Kyle's left) the photo's fleece is warm (golden-hour light
# from the field side: linear chroma R/G/B ~ 1.36/0.93/0.63) while the sky-lit IBL there is lilac (1.45/0.87/1.01):
# a pale pink-lilac band with a hard edge, the brightness right but the hue wrong. A per-vertex tint (multiplied
# into the AO vertex colour, i.e. the albedo) brings the diffuse colour to the photo's smoothed chroma.
TINT_ATTR = C.FLEECE_TINT_ATTR   # the hoodie's point colour attribute carrying it (consumed and removed by the AO bake)
FLEECE_TINT_SIGMA = 10.0         # px: the photo's chroma, smoothed within the fleece pixels
FLEECE_TINT_EDGE = 8.0           # px: the mask's rim is left out (the matte there is the background's bleed)
FLEECE_TINT_MIN_W = 0.5          # least (smoothed) fleece-pixel fraction for the photo to decide
FLEECE_TINT_FACING = (0.10, 0.30)    # n.v ramp: grazing surfaces keep the geometric colour
FLEECE_TINT_RANGE = (0.55, 1.6)  # per-channel multiplier limits
FLEECE_FRAME_PX = 8.0            # the photo's frame: points within this of it take the fill (no edge where the photo
                                 # ends; a fade to 1 there left a dip between the photo values and the fill)
FLEECE_BODY_ROWS = 1130          # photo rows >= this: the fleece body (keeps its mean: c)
FLEECE_FILL_MM = 40.0            # unseen fleece fades from the nearest seen values to its former look over ~this
FLEECE_AO = C.VERTEX_AO          # vertex AO estimate (rays, distance m, strength): the one build_character bakes
FLEECE_ROUGH = 0.9               # the fleece material's roughness (the model's specular lobe)
FLEECE_SPECULAR = 0.25           # the fleece material's Specular IOR Level before the headroom
BODY_SHADE_PX = 1024             # the body's shade region in the occlusion atlas (its own UV layout, UVShade)
HOOD_SHADE_OVERSAMPLE = 3        # the hood's shade region: texels per grid step (rows ~1-2 mm: the lining band, creases)
BODY_SHADE_MARGIN = 0.006        # island margin of that layout (UV units: ~6 texels)

# photo pixels (landmark-derived) that are not in landmarks.json: the hood/body seam line
LAND_R_PX = [(561, 1125), (520, 1122), (470, 1113), (420, 1095), (372, 1068), (332, 1038), (300, 1008)]
LAND_L_PX = [(561, 1125), (610, 1122), (660, 1117), (705, 1110), (752, 1095), (792, 1075), (822, 1050), (842, 1022)]

SEED = 20261127

# ============================================================================ small math
def _norm(v):
    v = np.asarray(v, np.float64)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def _pchip_slopes(xs, ys):
    h = np.diff(xs)
    dl = np.diff(ys) / h
    n = len(xs)
    d = np.zeros(n)
    if n == 2:
        d[:] = dl[0]
        return d
    for k in range(1, n - 1):
        if dl[k - 1] * dl[k] <= 0:
            d[k] = 0.0
        else:
            w1 = 2 * h[k] + h[k - 1]
            w2 = h[k] + 2 * h[k - 1]
            d[k] = (w1 + w2) / (w1 / dl[k - 1] + w2 / dl[k])

    def end(h0, h1, d0, d1):
        v = ((2 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
        if np.sign(v) != np.sign(d0):
            return 0.0
        if np.sign(d0) != np.sign(d1) and abs(v) > abs(3 * d0):
            return 3 * d0
        return v
    d[0] = end(h[0], h[1], dl[0], dl[1])
    d[-1] = end(h[-1], h[-2], dl[-1], dl[-2])
    return d


def pchip(x, xs, ys):
    """Monotone piecewise-cubic interpolation (clamped at the ends)."""
    xs = np.asarray(xs, np.float64)
    ys = np.asarray(ys, np.float64)
    d = _pchip_slopes(xs, ys)
    x = np.clip(np.asarray(x, np.float64), xs[0], xs[-1])
    i = np.clip(np.searchsorted(xs, x, side='right') - 1, 0, len(xs) - 2)
    h = xs[i + 1] - xs[i]
    t = (x - xs[i]) / h
    t2 = t * t
    t3 = t2 * t
    return ((2 * t3 - 3 * t2 + 1) * ys[i] + (t3 - 2 * t2 + t) * h * d[i]
            + (-2 * t3 + 3 * t2) * ys[i + 1] + (t3 - t2) * h * d[i + 1])


def _clean_knots(kp, kv, min_sep=0.5):
    """Sort knots and drop ones closer than min_sep to the previous kept knot."""
    kp = np.asarray(kp, np.float64)
    kv = np.asarray(kv, np.float64)
    o = np.argsort(kp)
    kp, kv = kp[o], kv[o]
    keep = [0]
    for i in range(1, len(kp)):
        if kp[i] - kp[keep[-1]] >= min_sep:
            keep.append(i)
    return kp[keep], kv[keep]


def pchip_periodic(phi_deg, knots_deg, vals):
    """Periodic monotone interpolation over angles in degrees. Knots need not include +-180."""
    k = np.asarray(knots_deg, np.float64)
    v = np.asarray(vals, np.float64)
    if k[0] > -180.0 or k[-1] < 180.0:
        k, v = _clean_knots(k, v, 1e-6)
        kk = np.concatenate([k - 360.0, k, k + 360.0])
        vv = np.concatenate([v, v, v])
        p = (np.asarray(phi_deg, np.float64) + 180.0) % 360.0 - 180.0
        return pchip(p, kk, vv)
    return _pchip_periodic_full(phi_deg, k, v)


def _pchip_periodic_full(phi_deg, knots_deg, vals):
    k = np.asarray(knots_deg, np.float64)
    v = np.asarray(vals, np.float64)
    kk = np.concatenate([k[:-1] - 360.0, k, k[1:] + 360.0])
    vv = np.concatenate([v[:-1], v, v[1:]])
    p = (np.asarray(phi_deg, np.float64) + 180.0) % 360.0 - 180.0
    return pchip(p, kk, vv)


def smooth_periodic(v, sigma):
    """Gaussian smoothing of a periodic 1-D array (sigma in samples)."""
    if sigma <= 0:
        return np.asarray(v, np.float64)
    r = int(3 * sigma) + 1
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    v = np.asarray(v, np.float64)
    ext = np.concatenate([v[-r:], v, v[:r]])
    return np.convolve(ext, k, mode='valid')


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b * (1 - h) + a * h - k * h * (1 - h)


def smax(a, b, k):
    return -smin(-a, -b, k)


def sstep(e0, e1, x):
    return C.smoothstep(e0, e1, x)


def catmull_rom(points, counts, alpha=0.5):
    """Centripetal Catmull-Rom through points (N, D); counts[i] samples on segment i
    (end point excluded except for the last segment). Returns (M, D)."""
    P = np.asarray(points, np.float64)
    n = len(P)
    ext = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    out = []
    for i in range(n - 1):
        p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        t0 = 0.0
        t1 = t0 + max(np.linalg.norm(p1 - p0), 1e-9) ** alpha
        t2 = t1 + max(np.linalg.norm(p2 - p1), 1e-9) ** alpha
        t3 = t2 + max(np.linalg.norm(p3 - p2), 1e-9) ** alpha
        m = counts[i] + (1 if i == n - 2 else 0)
        ts = np.linspace(t1, t2, counts[i] + 1)[:m]
        t = ts[:, None]
        a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
        a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
        a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
        b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
        b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
        out.append((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2)
    return np.vstack(out)


def resample_polyline(P, n):
    P = np.asarray(P, np.float64)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, P[:, k]) for k in range(P.shape[1])], -1)


def arclen(P):
    return np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])


# ============================================================================ frame helpers
class Frame:
    """Spec-derived geometry shared by all parts (neck, hood axis, skeleton)."""

    def __init__(self, use_head=True):
        self.spec = C.spec()
        (self.ct, self.at), (self.cb, self.ab) = C.neck_ellipses(self.spec)
        self.axis = np.array([self.cb[0], self.cb[1]])            # vertical hood axis (x, y)
        self.L = C.landmarks()
        self.skel = C.skeleton(self.spec)
        self.neck_zbot = None
        self.neck_table = self._actual_neck_table() if use_head else None

    def tee_top_min(self):
        """Lowest allowed tee collar top: NECK_BASE + TEE_TOP_MIN when only the nominal neck is known;
        with head.py's neck in the scene (it continues well below NECK_BASE) the collar may follow the
        photo's neckline down to NECK_BASE + TEE_TOP_MIN_HEAD, as long as >= 15 mm of real neck stay below it."""
        if self.neck_table is None or self.neck_zbot is None or not np.isfinite(self.neck_zbot):
            return self.cb[2] + TEE_TOP_MIN
        return max(self.cb[2] + TEE_TOP_MIN_HEAD, self.neck_zbot + 0.015)

    # --- the real neck, when head.py's KM_Head is already in the scene (build_character order)
    NT_PHI = np.linspace(-180.0, 180.0, 145)
    NT_Z = np.linspace(1.40, 1.60, 81)

    def _actual_neck_table(self):
        """Radius of KM_Head's neck from the hood axis on a (phi, z) grid, or None.
        The collar and the hood clearance then use max(nominal, actual): head.py's neck deviates
        from the nominal ellipses by more than its +-3 mm tolerance in places."""
        if not HAVE_BPY:
            return None
        head = bpy.data.objects.get(C.OBJ_HEAD)
        if head is None or head.type != 'MESH':
            return None
        from mathutils import Vector
        dg = bpy.context.evaluated_depsgraph_get()
        ev = head.evaluated_get(dg)
        me = ev.to_mesh()
        mw = np.asarray(head.matrix_world)
        V = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get('co', V)
        V = (np.c_[V.reshape(-1, 3), np.ones(len(me.vertices))] @ mw.T)[:, :3]
        me.calc_loop_triangles()
        tris = [tuple(t.vertices) for t in me.loop_triangles]
        ev.to_mesh_clear()
        bvh = BVHTree.FromPolygons([tuple(v) for v in V], tris)
        T = np.full((len(self.NT_PHI), len(self.NT_Z)), np.nan)
        for i, a in enumerate(np.radians(self.NT_PHI)):
            d = Vector((math.sin(a), -math.cos(a), 0.0))
            for j, z in enumerate(self.NT_Z):
                loc, nrm, idx, dist = bvh.ray_cast(Vector((self.axis[0], self.axis[1], z)), d, 0.25)
                if loc is not None:
                    T[i, j] = dist
        nom = self.neck_radius(np.radians(self.NT_PHI)[:, None], self.NT_Z[None, :])
        bad = ~np.isfinite(T) | (T > nom + 0.03) | (T < nom - 0.03)
        # lowest height down to which the real neck is present at every angle (contiguous hits from
        # the top of the table): the tee collar may sit lower than NECK_BASE only above it
        zbot = []
        k0 = int(np.argmin(np.abs(self.NT_Z - self.cb[2])))       # the NECK_BASE level
        for i in range(len(self.NT_PHI)):
            ok = ~bad[i]
            if not ok[k0]:
                zbot.append(np.inf)
                continue
            j = k0
            while j > 0 and ok[j - 1]:
                j -= 1
            zbot.append(self.NT_Z[j])
        self.neck_zbot = float(np.max(zbot))
        T[bad] = nom[bad]
        dev = T - nom
        print(f'[hoodie] using KM_Head neck: deviation from nominal at z 1.44-1.50: '
              f'{dev[:, (self.NT_Z > 1.44) & (self.NT_Z < 1.50)].min() * 1000:.1f}..'
              f'{dev[:, (self.NT_Z > 1.44) & (self.NT_Z < 1.50)].max() * 1000:.1f} mm; '
              f'present down to z {self.neck_zbot:.3f} at every angle')
        return T

    def neck_radius_eff(self, phi, z):
        """max(nominal, actual KM_Head) neck radius: what the collar and hood must clear."""
        nom = self.neck_radius(phi, z)
        if self.neck_table is None:
            return nom
        a = (np.degrees(np.asarray(phi, np.float64)) + 180.0) % 360.0 - 180.0
        zz = np.clip(np.asarray(z, np.float64), self.NT_Z[0], self.NT_Z[-1])
        fi = (a - self.NT_PHI[0]) / (self.NT_PHI[1] - self.NT_PHI[0])
        fj = (zz - self.NT_Z[0]) / (self.NT_Z[1] - self.NT_Z[0])
        fi, fj = np.broadcast_arrays(fi, fj)
        i0 = np.clip(np.floor(fi).astype(int), 0, len(self.NT_PHI) - 2)
        j0 = np.clip(np.floor(fj).astype(int), 0, len(self.NT_Z) - 2)
        ti, tj = fi - i0, fj - j0
        T = self.neck_table
        act = ((T[i0, j0] * (1 - ti) + T[i0 + 1, j0] * ti) * (1 - tj)
               + (T[i0, j0 + 1] * (1 - ti) + T[i0 + 1, j0 + 1] * ti) * tj)
        return np.maximum(nom, act)

    # --- neck surface (generalised elliptic cylinder through the two ellipses)
    def neck_radius(self, phi, z):
        """Distance from the hood axis to the neck surface along direction phi at height z."""
        cb, ct, ab, at = self.cb, self.ct, self.ab, self.at
        t = np.clip((np.asarray(z, np.float64) - cb[2]) / (ct[2] - cb[2]), 0.0, 1.0)
        cx = cb[0] + t * (ct[0] - cb[0])
        cy = cb[1] + t * (ct[1] - cb[1])
        a = ab[0] + t * (at[0] - ab[0])
        b = ab[1] + t * (at[1] - ab[1])
        dx, dy = np.sin(phi), -np.cos(phi)
        ox, oy = self.axis[0] - cx, self.axis[1] - cy
        A = (dx / a) ** 2 + (dy / b) ** 2
        B = 2 * (ox * dx / a ** 2 + oy * dy / b ** 2)
        Cc = (ox / a) ** 2 + (oy / b) ** 2 - 1
        return (-B + np.sqrt(np.maximum(B * B - 4 * A * Cc, 0.0))) / (2 * A)

    def cyl(self, P):
        P = np.atleast_2d(P)
        dx = P[:, 0] - self.axis[0]
        dy = P[:, 1] - self.axis[1]
        return np.hypot(dx, dy), np.arctan2(dx, -dy), P[:, 2]

    def from_cyl(self, r, phi, z):
        r, phi, z = np.broadcast_arrays(np.asarray(r, np.float64), np.asarray(phi, np.float64),
                                        np.asarray(z, np.float64))
        return np.stack([self.axis[0] + r * np.sin(phi), self.axis[1] - r * np.cos(phi), z], -1)

    def skin_z(self, phi, r):
        """Height of the skin / tee floor around the neck."""
        deg = np.degrees(phi)
        z0 = pchip_periodic(deg, SK_PHI, SK_Z0)
        sl = pchip_periodic(deg, SK_PHI, SK_SLOPE)
        rn = self.neck_radius(phi, z0)
        return z0 - sl * np.maximum(r - rn, 0.0)


def yaw_matrix(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def to_local(P):
    """Character frame -> un-yawed torso frame."""
    R = yaw_matrix(YAW_DEG)
    Q = np.array(P, np.float64, copy=True)
    xy = Q[:, :2] - YAW_PIVOT
    Q[:, :2] = xy @ R + YAW_PIVOT      # = R^T applied to row vectors
    return Q


def to_char(Q):
    """Un-yawed torso frame -> character frame (inverse of to_local)."""
    R = yaw_matrix(YAW_DEG)
    P = np.array(Q, np.float64, copy=True)
    xy = P[:, :2] - YAW_PIVOT
    P[:, :2] = xy @ R.T + YAW_PIVOT
    return P


# ============================================================================ implicit body
def sd_round_cone(p, a, b, r1, r2):
    """Signed distance to a round cone (capsule with linearly varying radius)."""
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    ba = b - a
    l2 = float(ba @ ba)
    rr = r1 - r2
    a2 = l2 - rr * rr
    il2 = 1.0 / l2
    pa = p - a
    y = pa @ ba
    z = y - l2
    q = pa * l2 - y[:, None] * ba
    x2 = np.einsum('ij,ij->i', q, q)
    y2 = y * y * l2
    z2 = z * z * l2
    k = np.sign(rr) * rr * rr * x2
    d_end = np.sqrt(x2 + z2) * il2 - r2
    d_start = np.sqrt(x2 + y2) * il2 - r1
    d_mid = (np.sqrt(x2 * a2 * il2) + y * rr) * il2 - r1
    return np.where(np.sign(z) * a2 * z2 > k, d_end, np.where(np.sign(y) * a2 * y2 < k, d_start, d_mid))


def torso_top_h(x, y):
    sx = np.abs(x - 0.006)
    H = np.where(x < 0.006, pchip(sx, HS_X, HS_Z_R), pchip(sx, HS_X, HS_Z))
    dy = y - Y_RIDGE
    return H + np.where(dy < 0, -K_FRONT * dy * dy, -K_BACK * dy * dy)


class BodyField:
    """Signed distance (approximately metric) of the hoodie body + sleeves."""

    def __init__(self, frame: Frame):
        self.f = frame

    def torso_lateral(self, Q):
        x, y, z = Q[:, 0], Q[:, 1], Q[:, 2]
        a = pchip(z, T_Z, T_A)
        yf = pchip(z, T_Z, T_YF)
        yb = pchip(z, T_Z, T_YB)
        n = pchip(z, T_Z, T_N)
        cy = 0.5 * (yf + yb)
        b = 0.5 * (yb - yf)
        dx = np.abs(x)
        dy = np.abs(y - cy)
        rho = np.hypot(dx, dy) + 1e-9
        ux, uy = dx / rho, dy / rho
        R = 1.0 / ((ux / a) ** n + (uy / b) ** n) ** (1.0 / n)
        return rho - R

    def torso(self, P, Q):
        d_lat = self.torso_lateral(Q)
        x, y, z = P[:, 0], P[:, 1], P[:, 2]
        e = 1e-3
        h = torso_top_h(x, y)
        gx = (torso_top_h(x + e, y) - torso_top_h(x - e, y)) / (2 * e)
        gy = (torso_top_h(x, y + e) - torso_top_h(x, y - e)) / (2 * e)
        d_top = (z - h) / np.sqrt(1 + gx * gx + gy * gy)
        d = smax(d_lat, d_top, 0.028)
        d = smax(d, HEM_Z - z, 0.008)
        return d

    def sleeve(self, Q, sgn):
        chain = SLEEVES[sgn]
        d = None
        for (pa, ra), (pb, rb) in zip(chain[:-1], chain[1:]):
            di = sd_round_cone(Q, pa, pb, ra, rb)
            d = di if d is None else smin(d, di, 0.02)
        return d

    def parts(self, P):
        Q = to_local(P)
        t = self.torso(P, Q)
        sr = self.sleeve(Q, -1)
        sl = self.sleeve(Q, +1)
        return Q, t, sr, sl

    def crater(self, P):
        r, phi, z = self.f.cyl(P)
        Rk = pchip_periodic(np.degrees(phi), SK_PHI, K_R)
        zs = self.f.skin_z(phi, r)
        return np.maximum(r - Rk, (zs - 0.004) - z)

    def __call__(self, P):
        P = np.atleast_2d(np.asarray(P, np.float64))
        Q, t, sr, sl = self.parts(P)
        s_arm = np.minimum(sr, sl)
        d = smin(t, s_arm, 0.009)
        # crease where the hanging sleeve meets the torso side (below the armpit)
        crease = np.exp(-((t - s_arm) / 0.006) ** 2) * sstep(1.37, 1.30, Q[:, 2]) * sstep(0.95, 1.02, Q[:, 2])
        d = d + 0.0045 * crease
        d = d + self.details(P, Q, t, sr, sl)
        d = smax(d, -self.crater(P), 0.004)
        return d

    def details(self, P, Q, t, sr, sl):
        """Small displacements: hem/cuff steps, soft folds, dropped-shoulder seam grooves."""
        x, y, z = Q[:, 0], Q[:, 1], Q[:, 2]
        disp = np.zeros(len(P))
        on_t = sstep(0.02, 0.0, t)
        # ribbed hem: groove where the body blouses over the band
        disp += 0.0022 * np.exp(-((z - 1.043) / 0.006) ** 2) * on_t
        # soft drape folds above the hem (vertical, around the torso)
        th = np.arctan2(x, -y)
        amp = 0.0017 * sstep(1.20, 1.07, z) * sstep(0.96, 1.05, z)
        disp += amp * np.sin(7.0 * th + 1.3 * np.sin(3.0 * th + 0.7)) * on_t
        for sgn, ds in ((-1, sr), (1, sl)):
            near = sstep(0.02, 0.0, ds)
            chain = SLEEVES[sgn]
            zs = np.array([c[0][2] for c in chain])[::-1]
            cx = np.interp(z, zs, np.array([c[0][0] for c in chain])[::-1])
            cy = np.interp(z, zs, np.array([c[0][1] for c in chain])[::-1])
            psi = np.arctan2(y - cy, sgn * (x - cx))       # 0 = outer side, +-pi = inner side
            inner = 0.5 * (1 - np.cos(psi))                  # 1 on the inner side
            front_inner = np.clip(np.cos(psi + sgn * 0.0 - (-2.3)), 0, 1) ** 2   # crook of the elbow
            # elbow crook: a few horseshoe folds (front / inner side)
            ph = 2 * np.pi * (z - 1.09) / 0.031 + 0.9 * np.sin(2 * psi + sgn)
            disp += near * 0.0021 * np.exp(-((z - 1.14) / 0.045) ** 2) * (0.35 + 0.65 * front_inner) * np.sin(ph)
            # bunching above the cuff
            ph = 2 * np.pi * (z - 0.93) / 0.034 + 1.6 * np.sin(psi + 0.6 * sgn) + 0.8 * np.sin(2 * psi)
            bunch = 0.55 + 0.45 * np.sin(psi * 1.0 + 1.1 * sgn)
            disp += near * 0.0022 * bunch * np.exp(-((z - 0.958) / 0.022) ** 2) * np.sin(ph)
            # soft diagonal folds on the inner upper arm below the armpit
            ph = 2 * np.pi * (z + 0.35 * sgn * (x - cx)) / 0.05
            disp += near * 0.0011 * inner * sstep(1.38, 1.30, z) * sstep(1.18, 1.26, z) * np.sin(ph)
            # cuff groove (band top)
            disp += near * 0.002 * np.exp(-((z - 0.925) / 0.006) ** 2)
            # dropped-shoulder seam: plane through the armhole, normal outward-down
            n = _norm(np.array([sgn * 1.0, 0.0, -0.6]))
            p0 = np.array([sgn * 0.240, 0.0, 1.400])
            dist = (Q - p0) @ n
            mask = sstep(0.05, 0.0, np.abs(ds)) * sstep(1.20, 1.28, z)
            disp += 0.0035 * np.exp(-(dist / 0.0036) ** 2) * mask
        # armpit drag folds on the front of the torso (diagonal, from the armpits to the chest)
        for sgn in (-1, 1):
            a0 = np.array([sgn * 0.165, 1.335])
            a1 = np.array([sgn * 0.060, 1.215])
            dvec = a1 - a0
            L2 = dvec @ dvec
            rel = np.stack([x - a0[0], z - a0[1]], -1)
            sp = np.clip(rel @ dvec / L2, 0, 1)
            perp = rel - sp[:, None] * dvec
            dd = np.linalg.norm(perp, axis=1)
            front = sstep(-0.04, -0.09, y)
            disp -= 0.0022 * np.exp(-(dd / 0.012) ** 2) * np.sin(np.pi * sp) * front
            dd2 = np.linalg.norm(perp - np.array([0.0, -0.045]), axis=1)
            disp -= 0.0014 * np.exp(-(dd2 / 0.012) ** 2) * np.sin(np.pi * sp) * front
        return disp


# ============================================================================ surface nets
def eval_grid(field, lo, hi, h, chunk=400_000):
    xs = np.arange(lo[0], hi[0] + 1e-9, h)
    ys = np.arange(lo[1], hi[1] + 1e-9, h)
    zs = np.arange(lo[2], hi[2] + 1e-9, h)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing='ij')
    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], -1)
    out = np.empty(len(pts), np.float32)
    for i in range(0, len(pts), chunk):
        out[i:i + chunk] = field(pts[i:i + chunk])
    return out.reshape(X.shape), np.array([xs[0], ys[0], zs[0]])


def surface_nets(F, origin, h):
    """Naive surface nets: vertex per sign-changing cell, quad per sign-changing edge.
    Quads are oriented with outward (F > 0) normals."""
    nx, ny, nz = F.shape
    inside = F < 0
    cell_shape = (nx - 1, ny - 1, nz - 1)
    csum = np.zeros(cell_shape + (3,), np.float64)
    ccnt = np.zeros(cell_shape, np.int32)
    edges = []
    for a in range(3):
        sl0 = [slice(None)] * 3
        sl1 = [slice(None)] * 3
        sl0[a] = slice(0, -1)
        sl1[a] = slice(1, None)
        f0 = F[tuple(sl0)]
        f1 = F[tuple(sl1)]
        cross = inside[tuple(sl0)] != inside[tuple(sl1)]
        idx = np.argwhere(cross)
        t = f0[cross] / (f0[cross] - f1[cross])
        pos = idx.astype(np.float64)
        pos[:, a] += t
        b, c = (a + 1) % 3, (a + 2) % 3
        for ob in (0, 1):
            for oc in (0, 1):
                cidx = idx.copy()
                cidx[:, b] -= ob
                cidx[:, c] -= oc
                ok = np.all((cidx >= 0) & (cidx < np.array(cell_shape)), axis=1)
                ci = cidx[ok]
                np.add.at(csum, (ci[:, 0], ci[:, 1], ci[:, 2]), pos[ok])
                np.add.at(ccnt, (ci[:, 0], ci[:, 1], ci[:, 2]), 1)
        edges.append((a, idx, f0[cross] < 0))
    active = ccnt > 0
    vid = -np.ones(cell_shape, np.int64)
    vid[active] = np.arange(active.sum())
    verts = csum[active] / ccnt[active][:, None]
    verts = origin + verts * h
    quads = []
    for a, idx, inside0 in edges:
        b, c = (a + 1) % 3, (a + 2) % 3
        ok = (idx[:, b] >= 1) & (idx[:, c] >= 1) & (idx[:, b] <= np.array(F.shape)[b] - 2) & \
             (idx[:, c] <= np.array(F.shape)[c] - 2) & (idx[:, a] <= np.array(F.shape)[a] - 2)
        idx = idx[ok]
        ins = inside0[ok]

        def cell(db, dc):
            ci = idx.copy()
            ci[:, b] -= db
            ci[:, c] -= dc
            return vid[ci[:, 0], ci[:, 1], ci[:, 2]]
        q = np.stack([cell(1, 1), cell(0, 1), cell(0, 0), cell(1, 0)], -1)
        q = np.where(ins[:, None], q, q[:, ::-1])
        quads.append(q)
    quads = np.vstack(quads)
    quads = quads[np.all(quads >= 0, axis=1)]
    return verts, quads


def mesh_edges(faces):
    f = np.asarray(faces)
    k = f.shape[1]
    e = np.vstack([np.stack([f[:, i], f[:, (i + 1) % k]], -1) for i in range(k)])
    e = np.sort(e, axis=1)
    return np.unique(e, axis=0)


def poly_edges(faces):
    """Unique (sorted) edges of a list of polygons of any size."""
    e = [(f[i], f[(i + 1) % len(f)]) for f in faces for i in range(len(f))]
    e = np.sort(np.asarray(e, np.int64), axis=1)
    return np.unique(e, axis=0)


def laplacian_smooth(V, edges, iters=3, lam=0.5, fixed=None):
    V = V.copy()
    n = len(V)
    for _ in range(iters):
        acc = np.zeros_like(V)
        cnt = np.zeros(n)
        np.add.at(acc, edges[:, 0], V[edges[:, 1]])
        np.add.at(acc, edges[:, 1], V[edges[:, 0]])
        np.add.at(cnt, edges[:, 0], 1)
        np.add.at(cnt, edges[:, 1], 1)
        avg = acc / np.maximum(cnt, 1)[:, None]
        upd = V + lam * (avg - V)
        if fixed is not None:
            upd[fixed] = V[fixed]
        V = upd
    return V


def project_to_surface(V, field, iters=3, e=5e-4):
    V = V.copy()
    for _ in range(iters):
        f = field(V)
        g = np.stack([(field(V + np.array([e, 0, 0])) - field(V - np.array([e, 0, 0]))) / (2 * e),
                      (field(V + np.array([0, e, 0])) - field(V - np.array([0, e, 0]))) / (2 * e),
                      (field(V + np.array([0, 0, e])) - field(V - np.array([0, 0, e]))) / (2 * e)], -1)
        g2 = np.maximum(np.einsum('ij,ij->i', g, g), 1e-6)
        step = (f / g2)[:, None] * g
        V = V - np.clip(step, -0.004, 0.004)
    return V


def build_body_arrays(frame, field):
    t0 = time.time()
    F, origin = eval_grid(field, GRID_MIN, GRID_MAX, VOXEL)
    V, Q = surface_nets(F, origin, VOXEL)
    E = mesh_edges(Q)
    for _ in range(2):
        V = laplacian_smooth(V, E, iters=2, lam=0.5)
        V = project_to_surface(V, field, iters=2)
    print(f'[hoodie] body field {F.shape} -> {len(V)} verts {len(Q)} quads ({time.time() - t0:.1f}s)')
    return V, Q


# ============================================================================ ray casting helpers
def ray_first_root(func, uv, t0=1.0, t1=1.75, step=0.0015, from_outside=True):
    """For each pixel, march the camera ray and return the first point where func changes
    sign from + to - (outside -> inside). Returns (N, 3) points (nan where no hit)."""
    uv = np.atleast_2d(np.asarray(uv, np.float64))
    d = C.pixel_ray(uv)
    ts = np.arange(t0, t1, step)
    out = np.full((len(uv), 3), np.nan)
    for i in range(len(uv)):
        P = C.CAM_CHAR + ts[:, None] * d[i]
        f = func(P)
        s = np.nonzero((f[:-1] > 0) & (f[1:] <= 0))[0] if from_outside else np.nonzero(np.sign(f[:-1]) != np.sign(f[1:]))[0]
        if len(s) == 0:
            continue
        j = s[0]
        a, b = ts[j], ts[j + 1]
        fa, fb = f[j], f[j + 1]
        for _ in range(30):
            m = 0.5 * (a + b)
            fm = func((C.CAM_CHAR + m * d[i])[None])[0]
            if (fm > 0) == (fa > 0):
                a, fa = m, fm
            else:
                b, fb = m, fm
        out[i] = C.CAM_CHAR + 0.5 * (a + b) * d[i]
    return out


def densify_px(poly, step=6.0):
    P = np.asarray(poly, np.float64)
    L = arclen(P)[-1]
    return resample_polyline(P, max(2, int(L / step) + 1))


# ============================================================================ hood
class Hood:
    def __init__(self, frame: Frame, body: BodyField):
        self.f = frame
        self.body = body
        self._lip_tables()

    def gap(self, phi):
        return pchip_periodic(np.degrees(phi), H_PHI, H_GAP)

    def lip_surface(self, P):
        """+ outside the lip surface (neck offset by the gap), - inside."""
        r, phi, z = self.f.cyl(P)
        return r - (self.f.neck_radius_eff(phi, z) + self.gap(phi))

    def _photo_curve(self, key_px, surface, n_keep=None, step=5.0):
        """Ray-cast a photo polyline onto an implicit surface -> sorted (phi_deg, r, z) samples."""
        px = densify_px(key_px, step)
        P = ray_first_root(surface, px)
        ok = ~np.isnan(P[:, 0])
        r, phi, z = self.f.cyl(P[ok])
        return np.stack([np.degrees(phi), r, z], -1)

    def _lip_tables(self):
        """Lift the photo's V edges (hood opening against the tee) onto the lip surface -> z_lip(phi)."""
        L = self.f.L['hoodie']
        # only the part of the traced edge that lies against the tee (below the neck contact);
        # higher up the edge is the neck's silhouette (grazing rays) -> design knots instead
        segR = L['hood_inner_R'][3:][::-1]       # V tip -> (458, 1010)
        # Kyle's left: the traced V edge up to the end of the visible tee wedge (x ~640), then the
        # lining meets the skin: the lip follows the photo's skin line (neck.tee_neckline) up to x 690
        edge = np.asarray(L['hood_inner_L'][::-1], np.float64)          # V tip first, x increasing
        vL = [list(p) for p in edge if p[0] <= LINING_L_X0 - 8]
        xe = LINING_L_X0 - 6.0
        vL.append([xe, float(np.interp(xe, edge[:4, 0], edge[:4, 1]))])
        skin = [p for p in self.f.L['neck']['tee_neckline'] if LINING_L_X0 + 2 <= p[0] <= 690]
        if len(skin) < 2:
            C.degraded(PREFIX, f'neck.tee_neckline has {len(skin)} point(s) in photo x {LINING_L_X0 + 2:.0f}..690: the '
                               f'hood lip on Kyle\'s left cannot follow the skin line (lining fix inactive)')
        segL = vL + skin
        S = np.vstack([self._photo_curve(segR, self.lip_surface), self._photo_curve(segL, self.lip_surface)])
        S = S[np.argsort(S[:, 0])]
        self.lip_samples = S
        lo, hi = S[0, 0], S[-1, 0]
        knots = [(a, z) for a, z in H_LIP_SIDE if a < lo - 10 or a > hi + 10]
        knots += [(s[0], s[2]) for s in S]
        kp, kz = _clean_knots([k[0] for k in knots], [k[1] for k in knots], min_sep=2.0)
        self.lip_knots = (kp, kz)
        print(f'[hoodie] lip from photo: phi {lo:.1f}..{hi:.1f} deg, z {S[:, 2].min():.3f}..{S[:, 2].max():.3f}')

    def z_lip(self, phi):
        kp, kz = self.lip_knots
        return pchip_periodic(np.degrees(phi), kp, kz)

    def body_r_at(self, phi, z, r0=0.05, r1=0.32):
        """Outermost body-surface radius along direction phi at height z (nan if no hit)."""
        phi = np.atleast_1d(phi)
        z = np.broadcast_to(np.asarray(z, np.float64), phi.shape)
        rs = np.linspace(r1, r0, 270)
        P = self.f.from_cyl(rs[None, :], phi[:, None], z[:, None])
        f = self.body(P.reshape(-1, 3)).reshape(P.shape[:2])
        out = np.full(len(phi), np.nan)
        for i in range(len(phi)):
            j = np.nonzero(f[i] <= 0)[0]
            if len(j) == 0 or j[0] == 0:
                continue
            j = j[0]
            a, b = rs[j - 1], rs[j]
            fa, fb = f[i, j - 1], f[i, j]
            out[i] = a + (b - a) * fa / (fa - fb)
        return out

    def body_z_at(self, phi, r, z0=1.62, z1=1.20):
        """Top body-surface height at (phi, r) by a vertical march (nan if no hit)."""
        phi = np.atleast_1d(phi)
        r = np.broadcast_to(np.asarray(r, np.float64), phi.shape)
        zs = np.linspace(z0, z1, 420)
        P = self.f.from_cyl(r[:, None], phi[:, None], zs[None, :])
        f = self.body(P.reshape(-1, 3)).reshape(P.shape[:2])
        out = np.full(len(phi), np.nan)
        for i in range(len(phi)):
            j = np.nonzero(f[i] <= 0)[0]
            if len(j) == 0 or j[0] == 0:
                continue
            j = j[0]
            a, b = zs[j - 1], zs[j]
            fa, fb = f[i, j - 1], f[i, j]
            out[i] = a + (b - a) * fa / (fa - fb)
        return out

    def landing(self, phis):
        """Where the hood's outer wall meets the body: (r, z) per phi."""
        deg = np.degrees(phis)
        # front: photo seam line on the body surface
        S = np.vstack([self._photo_curve(LAND_R_PX, self.body, step=8.0),
                       self._photo_curve(LAND_L_PX, self.body, step=8.0)])
        S = S[np.argsort(S[:, 0])]
        self.land_samples = S
        kp_r, kr = _clean_knots(S[:, 0], S[:, 1], 2.0)
        kp_z, kz = _clean_knots(S[:, 0], S[:, 2], 2.0)
        lo, hi = kp_r[0], kp_r[-1]
        inside = (deg > lo) & (deg < hi)
        r_front = np.interp(deg, kp_r, kr)
        z_front = np.interp(deg, kp_z, kz)
        # sides: vertical march at the design radius
        r_side = pchip_periodic(deg, H_PHI, H_LAND_R)
        z_side = self.body_z_at(phis, r_side)
        # back: horizontal march at the design height
        z_back = pchip_periodic(deg, H_PHI, H_LAND_Z)
        r_back = self.body_r_at(phis, z_back)
        a = np.abs(deg)
        w_side = sstep(48.0, 72.0, a) * sstep(152.0, 108.0, a)
        w_front = np.where(inside, 1.0 - w_side, 0.0)
        w_back = 1.0 - w_side - w_front
        r = np.nan_to_num(r_front) * w_front + np.nan_to_num(r_side) * w_side + np.nan_to_num(r_back) * w_back
        z = np.nan_to_num(z_front) * w_front + np.nan_to_num(z_side) * w_side + np.nan_to_num(z_back) * w_back
        bad = np.isnan(z_side) & (w_side > 0) | np.isnan(r_back) & (w_back > 0)
        if bad.any():
            C.degraded(PREFIX, f'hood landing march failed at phi {np.round(deg[bad], 1).tolist()} (landing at r 0 there)')
        return r, z

    def profiles(self, n_phi=N_PHI_HOOD):
        f = self.f
        u = np.linspace(-1.0, 1.0, n_phi, endpoint=False)
        a = HOOD_PHI_DENSITY
        phis = np.radians(180.0 * u * (a + (1 - a) * u * u))
        deg = np.degrees(phis)
        zl = self.z_lip(phis)
        rn_l = f.neck_radius_eff(phis, zl)        # the photo edges were ray-cast onto this same surface
        rl = rn_l + self.gap(phis)
        arch_dr = pchip_periodic(deg, H_PHI, H_ARCH_DR)
        arch_dz = pchip_periodic(deg, H_PHI, H_ARCH_DZ)
        # absolute arch heights where given (sides/back), relative to the lip elsewhere
        az_abs = np.array([np.nan if v is None else v for v in H_ARCH_Z])
        has = ~np.isnan(az_abs)
        w_abs = pchip_periodic(deg, H_PHI, has.astype(float))
        za_abs = pchip_periodic(deg, np.array(H_PHI)[has], az_abs[has])
        za = (1 - np.clip(w_abs, 0, 1)) * (zl + arch_dz) + np.clip(w_abs, 0, 1) * za_abs
        za = np.where(np.clip(w_abs, 0, 1) < 1e-3, zl + arch_dz, za)
        ra = rl + arch_dr
        trench = pchip_periodic(deg, H_PHI, H_TRENCH)
        bulge = pchip_periodic(deg, H_PHI, H_BULGE)
        lipw = pchip_periodic(deg, H_PHI, H_LIPW)
        rland, zland = self.landing(phis)
        # inner bottom: under the flap at the front; at the sides the inner wall hangs straight down from
        # the lip (a slot between hood and neck: the photo shows a dark band there, the tee at its bottom),
        # never outside the lip where the lip hugs the neck
        rq_side = f.neck_radius_eff(phis, zl - 0.02) + 0.009
        rq_slot = rl - 0.35 * lipw - 0.0015
        wf = sstep(46.0, 34.0, np.abs(deg))
        rq = np.maximum(rq_side, wf * (rl - 0.010) + (1 - wf) * rq_side)
        ws = sstep(38.0, 52.0, np.abs(deg)) * HOOD_SLOT
        rq = (1 - ws) * rq + ws * np.maximum(rq_slot, f.neck_radius_eff(phis, zl - 0.02) + 0.0045)
        rq = np.minimum(rq, rl - 0.0015)
        # smooth everything along phi (keep the V of the lip sharp at the front)
        sg = 2.2
        zl_s = smooth_periodic(zl, sg)
        wv = sstep(4.0, 14.0, np.abs(deg))
        zl = wv * zl_s + (1 - wv) * zl
        rl, za, ra = smooth_periodic(rl, sg), smooth_periodic(za, sg), smooth_periodic(ra, sg)
        rland, zland = smooth_periodic(rland, 3.0), smooth_periodic(zland, 3.0)
        rq = smooth_periodic(rq, sg)
        zq = f.skin_z(phis, rq) - 0.003
        # body normal at the landing (in the (r, z) half plane) for the curled hood edge
        e = 6e-4
        def bf(dr, dz):
            return self.body(f.from_cyl(rland + dr, phis, zland + dz))
        gr = (bf(e, 0) - bf(-e, 0)) / (2 * e)
        gz = (bf(0, e) - bf(0, -e)) / (2 * e)
        nbody = _norm(np.stack([gr, gz], -1))
        over = pchip_periodic(deg, H_PHI, H_OVER)
        prof = []
        for i in range(n_phi):
            ws = min(lipw[i], 0.45 * max(zl[i] - zland[i], 0.004))      # usable lip size (small at the V tip)
            P0 = np.array([rq[i], zq[i]])
            Lp = np.array([rl[i], zl[i]])                                # lip top (opening edge)
            Lia = np.array([rl[i] - 0.40 * ws, zl[i] - 0.70 * ws])      # inner shoulder of the rolled edge
            wt = sstep(0.004, 0.016, (zl[i] - zq[i]) - 0.70 * ws)
            Li = wt * Lia + (1 - wt) * 0.5 * (P0 + Lp)
            A0 = np.array([ra[i], za[i]])                                # top of the outer roll (arch)
            d = trench[i]
            tw = float(sstep(0.003, 0.010, d))                           # 1 where there is a cavity (sides)
            # sides: round tongue top, a U-shaped cavity under the roll's overhanging inner edge
            Lo_t = np.array([rl[i] + 0.45 * ws, zl[i] - 0.70 * ws])
            ov = min(over[i], max(A0[0] - 0.5 * HOOD_ROLL_W - Lo_t[0] - 0.006, 0.0))
            Ai_t = np.array([A0[0] - 0.5 * HOOD_ROLL_W - ov, A0[1] - 0.55 * HOOD_ROLL_W])
            mouth = Ai_t[0] - Lo_t[0]
            B_t = np.array([Lo_t[0] + 0.55 * mouth + 0.7 * ov,          # towards the overhang when ov > 0
                            min(min(zl[i], za[i]) - d, Lo_t[1] - 0.004, Ai_t[1] - 0.006)])
            # front (no cavity): the opening edge turns over onto the flap's roof towards the arch
            ch = A0 - Lp
            nch = np.array([-ch[1], ch[0]]) / max(np.linalg.norm(ch), 1e-9)
            if nch[1] < 0:
                nch = -nch
            Lo_f = Lp + 0.22 * ch + 0.0008 * nch
            B_f = Lp + 0.47 * ch + 0.0012 * nch
            Ai_f = Lp + 0.74 * ch + 0.0008 * nch
            Lo = tw * Lo_t + (1 - tw) * Lo_f
            B = tw * B_t + (1 - tw) * B_f
            Ai = tw * Ai_t + (1 - tw) * Ai_f
            PB = np.array([rland[i], zland[i]])
            mid = 0.5 * (A0 + PB)
            tdir = _norm(PB - A0)
            nout = np.array([tdir[1], -tdir[0]])
            if nout[0] < 0:
                nout = -nout
            P5 = mid + bulge[i] * nout
            nb = nbody[i]
            P6 = PB + 0.0045 * nb
            tk = (P5 - PB) - ((P5 - PB) @ nb) * nb
            tk = tk / max(np.linalg.norm(tk), 1e-9)
            P7 = PB - 0.0015 * nb + 0.003 * tk
            P8 = PB - 0.007 * nb
            prof.append(np.array([P0, Li, Lp, Lo, B, Ai, A0, P5, P6, P7, P8], np.float64))
        self.params = dict(phis=phis, zl=zl, rl=rl, za=za, ra=ra, rq=rq, zq=zq, rland=rland, zland=zland)
        return phis, prof

    def mesh(self, n_phi=N_PHI_HOOD):
        f = self.f
        phis, prof = self.profiles(n_phi)
        deg = np.degrees(phis)
        front_w = sstep(82.0, 62.0, np.abs(deg))
        # sample every segment between consecutive control points with a fixed count, uniform in
        # arc length inside the segment: stations move smoothly with phi (no aliasing of the crest).
        # In the segment that carries the stitch line (front), the stations crowd around it (smooth
        # density bump, ~1.5 mm spacing) so the groove is resolved.
        counts = HOOD_SEG_COUNTS
        sl = HOOD_STITCH_FROM_LIP
        R = []
        S_row = []
        T_row = []
        for i, pts in enumerate(prof):
            dense = catmull_rom(pts, [24] * (len(pts) - 1))
            s_d = arclen(dense)
            s_star = s_d[HOOD_LIP_PT * 24] + sl
            srow = []
            for k in range(len(pts) - 1):
                seg = dense[k * 24:(k + 1) * 24 + 1]
                sk = arclen(seg)
                n = counts[k]
                if k == HOOD_STITCH_SEG and front_w[i] > 1e-3:
                    ss = np.linspace(0.0, sk[-1], 241)
                    rho = 1.0 + HOOD_STITCH_DENSITY * front_w[i] * np.exp(-((s_d[k * 24] + ss - s_star) / 0.0025) ** 2)
                    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (rho[1:] + rho[:-1]) * np.diff(ss))])
                    t = np.interp(np.linspace(0.0, 1.0, n + 1)[:-1], cdf / cdf[-1], ss)
                else:
                    t = np.linspace(0.0, sk[-1], n + 1)[:-1]
                srow.append(s_d[k * 24] + t)
            srow.append(s_d[-1:])
            srow = np.concatenate(srow)
            R.append(np.stack([np.interp(srow, s_d, dense[:, 0]), np.interp(srow, s_d, dense[:, 1])], -1))
            # tangent of the (undisplaced) curve over a +-1.5 mm stencil: the displacement direction
            ta = np.stack([np.interp(srow + 0.0015, s_d, dense[:, c]) - np.interp(srow - 0.0015, s_d, dense[:, c])
                           for c in range(2)], -1)
            S_row.append(srow - srow[sum(counts[:HOOD_LIP_PT])])
            T_row.append(ta)
        R = np.stack(R)
        n_in = sum(counts[:HOOD_LIP_PT])
        self.lip_row = n_in
        # drawstring channel along the opening edge: a rounded bulge from the lip to the stitch
        # line, then the stitch groove (front half of the hood only)
        s_from_lip = np.stack(S_row)
        tang = np.stack(T_row)
        tang = tang / np.maximum(np.linalg.norm(tang, axis=-1, keepdims=True), 1e-9)
        outward = np.stack([-tang[:, :, 1], tang[:, :, 0]], -1)
        # weaker where the flap is short (V tip): the profile turns tightly there
        size = sstep(0.012, 0.035, self.params['zl'] - self.params['zland'])[:, None]
        front = front_w[:, None] * (0.25 + 0.75 * size)
        chan = HOOD_CHAN_AMP * sstep(0.0, 0.005, s_from_lip) * sstep(sl, sl - 0.006, s_from_lip)
        groove = -HOOD_GROOVE_DEPTH * np.exp(-((s_from_lip - sl) / HOOD_GROOVE_W) ** 2)
        # V overlap: Kyle's left flap lies over the right one; its edge runs from the V tip
        # down and to Kyle's right (photo: (565, 1093) -> (533, 1118))
        phi_e = 1.0 - 15.0 * np.clip(s_from_lip / 0.024, 0.0, 1.0)
        over = sstep(-1.3, 1.3, deg[:, None] - phi_e) * sstep(42.0, 16.0, deg)[:, None]
        over = over * sstep(-0.002, 0.004, s_from_lip) * (s_from_lip > -0.003)
        # broad offsets (channel bulge, flap overlap) move along one direction per angle (the outward
        # normal of the lip -> bulge chord): offsetting along the local normal folds the rows at the
        # concave turn where the rolled edge meets the flap. The narrow stitch groove follows the surface.
        chord = np.stack([p[HOOD_BULGE_PT] - p[HOOD_LIP_PT] for p in prof])
        nfix = _norm(np.stack([-chord[:, 1], chord[:, 0]], -1))
        nfix = np.where(nfix[:, :1] < 0, -nfix, nfix)
        broad = front * chan * (s_from_lip > 0) + 0.0024 * over
        R = R + broad[:, :, None] * nfix[:, None, :] + (front * groove * (s_from_lip > 0))[:, :, None] * outward
        self.s_from_lip = s_from_lip
        # clearance from the neck (>= 4.5 mm) for everything inside the lip
        nT = R.shape[1]
        rn = f.neck_radius_eff(phis[:, None], R[:, :, 1])
        inner = np.arange(nT)[None, :] <= n_in + 2
        R[:, :, 0] = np.where(inner, np.maximum(R[:, :, 0], rn + 0.0045), R[:, :, 0])
        self.R = R
        self.phis = phis
        P = f.from_cyl(R[:, :, 0], phis[:, None], R[:, :, 1])
        self.grid = P
        nP = P.shape[0]
        # faces (wrap around in phi)
        faces = []
        uvs = []
        # world-scale UVs: v = profile arc length, u = arc length around at each row
        prof_s = np.stack([arclen(P[i]) for i in range(nP)])
        ring = np.vstack([P, P[:1]])
        seg = np.linalg.norm(np.diff(ring, axis=0), axis=2)        # (nP, nT)
        u_acc = np.vstack([np.zeros((1, nT)), np.cumsum(seg, axis=0)])  # (nP+1, nT)
        for i in range(nP):
            i2 = (i + 1) % nP
            for j in range(nT - 1):
                faces.append((i * nT + j, i2 * nT + j, i2 * nT + j + 1, i * nT + j + 1))
                uvs.extend([(u_acc[i, j], prof_s[i, j]), (u_acc[i + 1, j], prof_s[i2, j]),
                            (u_acc[i + 1, j + 1], prof_s[i2, j + 1]), (u_acc[i, j + 1], prof_s[i, j + 1])])
        V = P.reshape(-1, 3)
        uv = np.asarray(uvs) / TILE_M
        arch_row = sum(HOOD_SEG_COUNTS[:HOOD_ARCH_PT])
        jj = np.tile(np.arange(nT - 1), nP)
        self.outer_face_mask = (jj > arch_row + 2) & (jj < arch_row + HOOD_SEG_COUNTS[HOOD_ARCH_PT]
                                                      + HOOD_SEG_COUNTS[HOOD_ARCH_PT + 1])
        return V, np.asarray(faces), uv

    def shade(self):
        """Per-vertex (nP, nT) occlusion of the hood sheet beyond the baked vertex AO (see HOOD_SHADE_*): the inner
        wall below the lip and the side cavity under the outer roll sit in the head's shadow in the photo (no cast
        shadows in three.js; the vertex AO is capped at 1 - 0.65). Kyle's left is the shadow side."""
        deg = np.degrees(self.phis)[:, None]
        s = self.s_from_lip
        nT = s.shape[1]
        rows = np.arange(nT)[None, :]
        r_b = HOOD_SHADE_CAV_ROW                                      # around B (the cavity bottom) and Ai
        side = sstep(HOOD_SHADE_PHI[0], HOOD_SHADE_PHI[1], np.abs(deg))
        left = sstep(-15.0, 15.0, deg)                                # 1 on Kyle's left (+X), 0 on his right
        inner = sstep(HOOD_SHADE_INNER_S[0], HOOD_SHADE_INNER_S[1], s)
        f_in = HOOD_SHADE_INNER[0] * (1 - left) + HOOD_SHADE_INNER[1] * left
        tw = sstep(0.003, 0.010, pchip_periodic(deg[:, 0], H_PHI, H_TRENCH))[:, None]
        cav = tw * np.exp(-0.5 * ((rows - r_b) / HOOD_SHADE_CAV_W) ** 2)
        f_cav = HOOD_SHADE_CAV[0] * (1 - left) + HOOD_SHADE_CAV[1] * left
        dark = side * np.maximum(inner * (1 - f_in), cav * (1 - f_cav))
        return np.clip(1.0 - dark, 0.0, 1.0)


# ============================================================================ silhouette warp
def outline_targets(L):
    """Target photo extents per row from the traced hoodie outlines."""
    H = C.IMG_H
    ys = np.arange(H) + 0.5
    oR = np.asarray(L['hoodie']['outline_R'], np.float64)
    oL = np.asarray(L['hoodie']['outline_L'], np.float64)
    uR = np.interp(ys, oR[:, 1], oR[:, 0], left=np.nan, right=oR[-1, 0])
    uL = np.interp(ys, oL[:, 1], oL[:, 0], left=np.nan, right=oL[-1, 0])
    # round the polyline corners (sigma 6 rows) where defined
    for u in (uR, uL):
        ok = np.isfinite(u)
        v = u[ok]
        k = np.exp(-0.5 * (np.arange(-18, 19) / 6.0) ** 2)
        k /= k.sum()
        u[ok] = np.convolve(np.pad(v, 18, mode='edge'), k, mode='valid')
    return uR, uL


def projected_extents(V, faces, nrows):
    """Leftmost / rightmost projected u per image row (rows 0..nrows-1), via edge crossings."""
    uv, _ = C.project(V)
    E = mesh_edges(faces)
    a, b = uv[E[:, 0]], uv[E[:, 1]]
    vmin = np.minimum(a[:, 1], b[:, 1])
    vmax = np.maximum(a[:, 1], b[:, 1])
    r0 = np.ceil(vmin - 0.5).astype(int)
    r1 = np.floor(vmax - 0.5).astype(int)
    n = np.maximum(r1 - r0 + 1, 0)
    sel = n > 0
    a, b, r0, n = a[sel], b[sel], r0[sel], n[sel]
    rep = np.repeat(np.arange(len(n)), n)
    off = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    row = r0[rep] + off
    yc = row + 0.5
    dv = b[rep, 1] - a[rep, 1]
    t = np.where(np.abs(dv) > 1e-9, (yc - a[rep, 1]) / np.where(np.abs(dv) > 1e-9, dv, 1), 0.0)
    u = a[rep, 0] + t * (b[rep, 0] - a[rep, 0])
    ok = (row >= 0) & (row < nrows)
    umin = np.full(nrows, np.inf)
    umax = np.full(nrows, -np.inf)
    np.minimum.at(umin, row[ok], u[ok])
    np.maximum.at(umax, row[ok], u[ok])
    # vertices too (rows touched only at a vertex)
    return umin, umax


class SilhouetteWarp:
    """Row-wise lateral correction in camera space so the projected outline matches the photo."""

    def __init__(self, V_list, F_list, L, row_lo=905, row_fit_hi=1447, fade_rows=260, max_px=45.0):
        nrows = C.IMG_H + fade_rows + 40
        umin = np.full(nrows, np.inf)
        umax = np.full(nrows, -np.inf)
        for V, F in zip(V_list, F_list):
            a, b = projected_extents(V, F, nrows)
            umin = np.minimum(umin, a)
            umax = np.maximum(umax, b)
        tR, tL = outline_targets(L)
        rows = np.arange(nrows)
        dR = np.zeros(nrows)
        dL = np.zeros(nrows)
        fit = (rows >= row_lo) & (rows <= row_fit_hi) & np.isfinite(umin) & np.isfinite(umax)
        fit[:C.IMG_H] &= np.isfinite(tR[:min(C.IMG_H, nrows)]) & np.isfinite(tL[:min(C.IMG_H, nrows)])
        idx = np.nonzero(fit)[0]
        dR[idx] = tR[idx] - umin[idx]
        dL[idx] = tL[idx] - umax[idx]
        # extend: constant above row_lo (faded), faded to zero below the frame
        last = idx[-1]
        first = idx[0]
        dR[last + 1:] = dR[last] * np.clip(1 - (rows[last + 1:] - last) / fade_rows, 0, 1)
        dL[last + 1:] = dL[last] * np.clip(1 - (rows[last + 1:] - last) / fade_rows, 0, 1)
        dR[:first] = dR[first] * np.clip(1 - (first - rows[:first]) / 25.0, 0, 1)
        dL[:first] = dL[first] * np.clip(1 - (first - rows[:first]) / 25.0, 0, 1)
        k = np.exp(-0.5 * (np.arange(-27, 28) / 9.0) ** 2)
        k /= k.sum()
        dR = np.convolve(np.pad(dR, 27, mode='edge'), k, mode='valid')
        dL = np.convolve(np.pad(dL, 27, mode='edge'), k, mode='valid')
        self.dR = np.clip(dR, -max_px, max_px)
        self.dL = np.clip(dL, -max_px, max_px)
        cR = np.where(np.isfinite(tR), tR, np.nan)
        cL = np.where(np.isfinite(tL), tL, np.nan)
        cen = 0.5 * (cR + cL)
        half = 0.5 * (cL - cR)
        cen = np.concatenate([cen, np.full(nrows - len(cen), cen[-1])])
        half = np.concatenate([half, np.full(nrows - len(half), half[-1])])
        firstv = np.nonzero(np.isfinite(cen))[0][0]
        cen[:firstv] = cen[firstv]
        half[:firstv] = half[firstv]
        self.cen = cen
        self.half = half
        self.nrows = nrows
        self.before = (umin.copy(), umax.copy())

    def _du(self, uv):
        row = np.clip(uv[:, 1] - 0.5, 0, self.nrows - 1.001)
        r0 = np.floor(row).astype(int)
        fr = row - r0

        def lerp(a):
            return a[r0] * (1 - fr) + a[r0 + 1] * fr
        cen, half = lerp(self.cen), lerp(self.half)
        rel = (uv[:, 0] - cen) / np.maximum(half, 1.0)
        w = sstep(0.50, 0.95, np.abs(rel))
        return np.where(rel < 0, lerp(self.dR), lerp(self.dL)) * w

    def apply(self, V):
        uv, depth = C.project(V)
        uv2 = uv.copy()
        uv2[:, 0] += self._du(uv)
        return C.backproject(uv2, depth)

    def unapply(self, V):
        """Inverse of apply (fixed point: the shift varies slowly across the row)."""
        uv, depth = C.project(np.atleast_2d(V))
        src = uv.copy()
        for _ in range(5):
            src[:, 0] = uv[:, 0] - self._du(src)
        return C.backproject(src, depth)


# ============================================================================ rib bands
def _march_out(field, centers, dirs, r0=0.01, r1=0.30, n=240):
    """First outward crossing (inside -> outside) of the field from centres along dirs."""
    rs = np.linspace(r0, r1, n)
    P = centers[:, None, :] + rs[None, :, None] * dirs[:, None, :]
    f = field(P.reshape(-1, 3)).reshape(P.shape[:2])
    out = np.full(len(centers), np.nan)
    for i in range(len(centers)):
        j = np.nonzero(f[i] > 0)[0]
        if len(j) == 0 or j[0] == 0:
            continue
        j = j[0]
        a, b = rs[j - 1], rs[j]
        fa, fb = f[i, j - 1], f[i, j]
        out[i] = a + (b - a) * (-fa) / (fb - fa)
    return out


def rib_band(field, center_fn, frame_fn, rows, n_ribs, rib_amp, lift, cols_per_rib=2):
    """Ribbed knit band hugging the implicit body.
    rows: list of (s, extra_offset) along the band axis (s -> centre via center_fn, local frame via
    frame_fn(s) = (e1, e2) spanning the cross-section plane). Returns V, faces, uvs."""
    ncol = n_ribs * cols_per_rib
    th = np.linspace(0, 2 * np.pi, ncol, endpoint=False)
    rib = np.where(np.arange(ncol) % cols_per_rib == 0, 1.0, 0.0) if cols_per_rib == 2 else \
        0.5 + 0.5 * np.cos(th * n_ribs)
    V = []
    for s_, off in rows:
        c = center_fn(s_)
        e1, e2 = frame_fn(s_)
        dirs = np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2
        r = _march_out(field, np.repeat(c[None], ncol, 0), dirs)
        r = np.where(np.isfinite(r), r, np.nanmedian(r))
        rr = r + lift + off + (rib_amp * rib if off > -0.001 else 0.0)
        V.append(c + rr[:, None] * dirs)
    V = np.asarray(V)                       # (nrow, ncol, 3)
    nr = len(rows)
    faces, uvs = [], []
    arc = np.linalg.norm(np.diff(np.concatenate([V, V[:, :1]], 1), axis=1), axis=2)
    u_acc = np.concatenate([np.zeros((nr, 1)), np.cumsum(arc, 1)], 1)
    zrow = np.array([np.linalg.norm(V[i].mean(0) - V[0].mean(0)) for i in range(nr)])
    for i in range(nr - 1):
        for k in range(ncol):
            k2 = (k + 1) % ncol
            faces.append((i * ncol + k, (i + 1) * ncol + k, (i + 1) * ncol + k2, i * ncol + k2))
            uvs.extend([(u_acc[i, k], zrow[i]), (u_acc[i + 1, k], zrow[i + 1]),
                        (u_acc[i + 1, k + 1], zrow[i + 1]), (u_acc[i, k + 1], zrow[i])])
    return V.reshape(-1, 3), faces, np.asarray(uvs) / TILE_M


def build_rib_bands(body):
    """Hem band (z 0.977-1.047) and the two cuffs, as ribbed bands over the implicit body."""
    out = []
    # hem: around the torso axis (local frame), rows from the top (tucked) to the bottom (tucked)
    def hem_center(z):
        yf, yb = pchip(z, T_Z, T_YF), pchip(z, T_Z, T_YB)
        return to_char(np.array([[0.0, 0.5 * (yf + yb), z]]))[0]
    R = yaw_matrix(YAW_DEG)
    ex = np.array([R[0, 0], R[1, 0], 0.0])
    ey = np.array([R[0, 1], R[1, 1], 0.0])
    hem_rows = [(1.049, -0.004), (1.044, 0.0005), (1.034, 0.0), (1.018, 0.0), (1.001, 0.0), (0.990, 0.0),
                (0.9845, -0.0015), (0.9815, -0.007)]
    Vh, Fh, UVh = rib_band(body, hem_center, lambda z: (ex, -ey), hem_rows, n_ribs=118, rib_amp=0.0015, lift=0.0016)
    Fh, UVh = orient_grid_faces(Vh, Fh, UVh, np.ones(len(Fh), bool), lambda c: hem_center(c[2]))
    out.append(('hem', Vh, Fh, UVh))
    # cuffs: along the forearm axis between the last two chain points
    for sgn in (-1, 1):
        (p2, r2), (p3, r3) = SLEEVES[sgn][2], SLEEVES[sgn][3]
        q2 = to_char(np.array([p2]))[0]
        q3 = to_char(np.array([p3]))[0]
        ax = _norm(q3 - q2)
        e1 = _norm(np.cross(ax, np.array([0.0, 0.0, 1.0])) if abs(ax[2]) < 0.95 else np.cross(ax, [1.0, 0, 0]))
        e2 = np.cross(ax, e1)
        top = q2 + ax * 0.0 + (0.925 - q2[2]) / ax[2] * ax          # point on the axis at z = 0.925
        L = 0.058

        def cen(sv, top=top, ax=ax):
            return top + sv * ax
        rows = [(-0.004, -0.004), (0.0, 0.0005), (0.010, 0.0), (0.022, 0.0), (0.034, 0.0), (0.046, 0.0),
                (L, -0.0005)]
        Vc, Fc, UVc = rib_band(body, cen, lambda sv, e1=e1, e2=e2: (e1, e2), rows, n_ribs=38, rib_amp=0.0013,
                               lift=0.0014)
        Fc, UVc = orient_grid_faces(Vc, Fc, UVc, np.ones(len(Fc), bool),
                                    lambda c, top=top, ax=ax: top + ((c - top) @ ax) * ax)
        out.append((f'cuff{sgn}', Vc, Fc, UVc))
    return out


# ============================================================================ tee
def build_tee(frame: Frame, n_phi=96):
    f = frame
    phis = np.radians(np.linspace(-180, 180, n_phi, endpoint=False))
    deg = np.degrees(phis)
    # collar top: photo neckline (skin/tee luminance edge) lifted onto the neck that is really there
    # (max(nominal, KM_Head) + 3 mm, the rib's outer face), design values elsewhere. On Kyle's right the photo's
    # black collar climbs the side of the neck (TEE_NECK_R_PX: the skin edge beside it, rows 960-990)
    px = densify_px(list(TEE_NECK_R_PX) + [tuple(p) for p in f.L['neck']['tee_neckline']], 8.0)

    def neck_off(P):
        r, phi, z = f.cyl(P)
        return r - (f.neck_radius_eff(phi, z) + 0.003)
    Pn = ray_first_root(neck_off, px)
    ok = ~np.isnan(Pn[:, 0])
    r_, ph_, z_ = f.cyl(Pn[ok])
    S = np.stack([np.degrees(ph_), z_, px[ok][:, 0]], -1)
    S = S[np.argsort(S[:, 0])]
    # the angle at which the hood lining starts to meet the skin on Kyle's left
    sl = S[S[:, 0] > 0]
    sl = sl[np.argsort(sl[:, 2])]
    if len(sl) > 1:
        phi_lin = float(np.interp(LINING_L_X0, sl[:, 2], sl[:, 0]))
    else:
        phi_lin = 40.0
        C.degraded(PREFIX, f'the tee neckline on Kyle\'s left did not ray-cast onto the neck ({len(sl)} point(s)): '
                           f'the collar drops under the hood lining from phi {phi_lin} (a guess)')
    f.phi_lining_L = phi_lin
    kp = list(S[:, 0])
    kz = list(S[:, 1])
    for a, zz in zip(TEE_BACK_PHI, TEE_BACK_Z):
        if a < S[0, 0] - 10 or a > S[-1, 0] + 10:
            kp.append(a)
            kz.append(zz)
    kp, kz = _clean_knots(kp, kz, 2.0)
    zt = pchip_periodic(deg, kp, kz)
    # under the hood lining on Kyle's left the collar drops (relative to the photo line) out of sight
    drop = TEE_DROP_L * sstep(phi_lin - 1.0, phi_lin + 5.0, deg) * sstep(phi_lin + 52.0, phi_lin + 38.0, deg)
    zt = zt - drop
    zt = np.maximum(zt, f.tee_top_min())
    print(f'[hoodie] tee neckline from photo: phi {S[0, 0]:.1f}..{S[-1, 0]:.1f}, z {S[:, 1].min():.3f}..{S[:, 1].max():.3f}; '
          f'lining meets the skin from phi {phi_lin:.1f} (collar -{TEE_DROP_L * 1000:.0f} mm there); '
          f'collar top >= {f.tee_top_min():.4f}')
    Rk = pchip_periodic(deg, SK_PHI, K_R)
    prof = []
    for i in range(n_phi):
        ph = phis[i]
        z = zt[i]
        rn = lambda zz: float(f.neck_radius_eff(ph, zz))  # noqa: E731
        zb = z - 0.016
        zfl = float(f.skin_z(ph, rn(zb) + 0.006))
        zb = min(zb, zfl + 0.0012)
        pts = [
            (rn(z - 0.024) + 0.0010, z - 0.024),
            (rn(z - 0.006) + 0.0007, z - 0.006),
            (rn(z) + 0.0012, z - 0.0008),
            (rn(z) + 0.0030, z + 0.0008),
            (rn(z) + 0.0052, z - 0.0022),
            (rn(zb) + 0.0058, zb + 0.002),
        ]
        rr = rn(zb) + 0.0058
        # bib on the skin floor, out under the hood and into the body
        for dr in (0.004, 0.012, 0.022):
            r = rr + dr
            if r > Rk[i] + 0.006:
                break
            pts.append((r, float(f.skin_z(ph, r)) + 0.0012))
        r_end = max(rr + 0.026, Rk[i] + 0.010)
        pts.append((r_end - 0.003, float(f.skin_z(ph, r_end - 0.003)) + 0.0010))
        pts.append((r_end, float(f.skin_z(ph, r_end)) - 0.006))
        pts = np.array(pts)
        c = catmull_rom(pts, [4] * (len(pts) - 1))
        prof.append(resample_polyline(c, TEE_ROWS))
    R = np.stack(prof)
    collar_rows = 9
    P = f.from_cyl(R[:, :, 0], phis[:, None], R[:, :, 1])
    nP, nT = P.shape[:2]
    faces, uvs = [], []
    prof_s = np.stack([arclen(P[i]) for i in range(nP)])
    ring = np.vstack([P, P[:1]])
    seg = np.linalg.norm(np.diff(ring, axis=0), axis=2)
    u_acc = np.vstack([np.zeros((1, nT)), np.cumsum(seg, axis=0)])
    TEE_TILE = 0.05
    for i in range(nP):
        i2 = (i + 1) % nP
        for j in range(nT - 1):
            faces.append((i * nT + j, i * nT + j + 1, i2 * nT + j + 1, i2 * nT + j))
            uvs.extend([(u_acc[i, j], prof_s[i, j]), (u_acc[i, j + 1], prof_s[i, j + 1]),
                        (u_acc[i + 1, j + 1], prof_s[i2, j + 1]), (u_acc[i + 1, j], prof_s[i2, j])])
    uv = np.asarray(uvs) / TEE_TILE
    return P.reshape(-1, 3), np.asarray(faces), uv, dict(zt=zt, phis=phis)


# ============================================================================ fleece shading (photo, IBL model)
# three.js r187's DFG LUT (16 x 16, RG = scale, bias), the three roughest columns (roughness 0.844, 0.906, 0.969;
# rows: n.v = (i + 0.5) / 16). Its F90 term (bias) makes a rough dielectric's image-based specular ~2.6 x stronger at
# n.v 0.2 than face-on, which the older analytic DFGApprox (~0 bias at roughness 0.9) left out.
_DFG_ROUGH = (0.84375, 0.90625, 0.96875)
_DFG_A = np.array([
    [0.8657, 0.7856, 0.7324, 0.6919, 0.6582, 0.6304, 0.6074, 0.5869, 0.5698, 0.5547, 0.5415, 0.5303, 0.5200, 0.5112, 0.5039, 0.4971],
    [0.8643, 0.7720, 0.7095, 0.6611, 0.6221, 0.5894, 0.5610, 0.5366, 0.5151, 0.4963, 0.4792, 0.4641, 0.4504, 0.4382, 0.4270, 0.4170],
    [0.8599, 0.7549, 0.6836, 0.6284, 0.5840, 0.5464, 0.5142, 0.4861, 0.4614, 0.4395, 0.4197, 0.4021, 0.3860, 0.3711, 0.3577, 0.3452]])
_DFG_B = np.array([
    [0.05371, 0.03937, 0.02954, 0.02226, 0.01674, 0.01251, 0.00925, 0.00674, 0.00483, 0.00337, 0.00228, 0.00148, 0.00091, 0.00052, 0.00026, 0.00010],
    [0.04544, 0.03241, 0.02383, 0.01770, 0.01316, 0.00974, 0.00716, 0.00520, 0.00371, 0.00260, 0.00177, 0.00116, 0.00072, 0.00042, 0.00021, 0.00008],
    [0.03903, 0.02698, 0.01944, 0.01420, 0.01041, 0.00763, 0.00557, 0.00402, 0.00286, 0.00200, 0.00137, 0.00090, 0.00057, 0.00033, 0.00017, 0.00007]])


def _dfg(rough, dotNV):
    """(scale, bias) of three.js's DFG LUT (bilinear, clamped) for a roughness in 0.84..0.97."""
    fr = float(np.clip(np.interp(rough, _DFG_ROUGH, [0.0, 1.0, 2.0]), 0.0, 2.0))
    i0 = min(int(fr), 1)
    t = fr - i0
    y = np.clip(np.asarray(dotNV, np.float64) * 16.0 - 0.5, 0.0, 15.0)
    j0 = np.clip(np.floor(y).astype(int), 0, 14)
    fy = y - j0

    def col(tab):
        c = tab[i0] * (1 - t) + tab[i0 + 1] * t
        return c[j0] * (1 - fy) + c[j0 + 1] * fy
    return col(_DFG_A), col(_DFG_B)


def _sh9(n):
    x, y, z = n[..., 0], n[..., 1], n[..., 2]
    return np.stack([0.282095 * np.ones_like(x), 0.488603 * y, 0.488603 * z, 0.488603 * x,
                     1.092548 * x * y, 1.092548 * y * z, 0.315392 * (3 * z * z - 1), 1.092548 * x * z,
                     0.546274 * (x * x - y * y)], -1)


def _subject_light():
    """The subject light as the viewer builds it, in the character frame (Z up): the environment's sky light
    (textures/env_sky_light_equirect.png x ENV_LIGHT_GAIN, upper hemisphere; Blender equirect convention), the straw
    ground below, x SUBJECT_GAIN. (The same light face_texture.env_radiance delights the skin with.)
    Returns directions (h, w, 3), linear radiance (h, w, 3), solid angles (h, w)."""
    img = C.read_image(C.tex_path('env_sky_light_equirect.png'))[..., :3]
    lin = C.srgb_to_linear(img) * np.array(C.ENV_LIGHT_GAIN)
    h, w, _ = lin.shape
    v = 1.0 - (np.arange(h) + 0.5) / h
    u = (np.arange(w) + 0.5) / w
    U, Vv = np.meshgrid(u, v)
    phi = math.pi - U * 2 * math.pi
    el = (Vv - 0.5) * math.pi
    d = np.stack([np.cos(el) * np.cos(phi), np.cos(el) * np.sin(phi), np.sin(el)], -1)
    ground = C.srgb_to_linear(np.array(C.GROUND_SRGB))
    L = np.where((d[..., 2] < 0)[..., None], ground[None, None, :], lin) * np.array(C.SUBJECT_GAIN)
    dw = (2 * math.pi / w) * (math.pi / h) * np.cos(el)
    return d, L, dw


def _lookup_dir(maps, dirs):
    """Bilinear lookup of an equirect map (Blender convention) by unit directions (n, 3)."""
    th, tw = maps.shape[:2]
    phi = np.arctan2(dirs[:, 1], dirs[:, 0])
    el = np.arcsin(np.clip(dirs[:, 2], -1.0, 1.0))
    u = ((math.pi - phi) / (2 * math.pi)) % 1.0
    v = 0.5 + el / math.pi
    x = u * tw - 0.5
    y = (1.0 - v) * th - 0.5
    x0 = np.floor(x).astype(int)
    y0 = np.clip(np.floor(y).astype(int), 0, th - 2)
    fx = (x - x0)[:, None]
    fy = np.clip(y - y0, 0.0, 1.0)[:, None]
    x0 %= tw
    x1 = (x0 + 1) % tw
    a = maps[y0, x0] * (1 - fx) + maps[y0, x1] * fx
    b = maps[y0 + 1, x0] * (1 - fx) + maps[y0 + 1, x1] * fx
    return a * (1 - fy) + b * fy


class FleeceIBL:
    """What three.js renders for the fleece (MeshPhysicalMaterial lit by the subject light's PMREM, r187:
    RE_IndirectSpecular_Physical), without its occlusion map: per point, linear RGB."""

    def __init__(self, rough=FLEECE_ROUGH, res=(48, 96), step=8):
        d, L, dw = _subject_light()
        Y = _sh9(d)
        coef = np.einsum('hwk,hwc,hw->kc', Y, L, dw)
        A = np.array([math.pi] + [2 * math.pi / 3] * 3 + [math.pi / 4] * 5)
        self.coef = coef * A[:, None] / math.pi                 # irradiance / pi (cosine-weighted irradiance)
        self.rough = rough
        # GGX-prefiltered radiance (split sum, n = v = R) on a coarse equirect: what the PMREM holds at this roughness
        h0, w0 = d.shape[:2]
        hs, ws = h0 // step, w0 // step
        dws = dw[:hs * step, :ws * step].reshape(hs, step, ws, step).sum((1, 3))
        Ls = ((L[:hs * step, :ws * step] * dw[:hs * step, :ws * step, None]).reshape(hs, step, ws, step, 3).sum((1, 3))
              / np.maximum(dws, 1e-12)[..., None])
        ds = _norm(d[:hs * step, :ws * step].reshape(hs, step, ws, step, 3).mean((1, 3)))
        src_d, src_L, src_w = ds.reshape(-1, 3), Ls.reshape(-1, 3), dws.reshape(-1)
        th, tw = res
        v = 1.0 - (np.arange(th) + 0.5) / th
        u = (np.arange(tw) + 0.5) / tw
        U, Vv = np.meshgrid(u, v)
        phi = math.pi - U * 2 * math.pi
        el = (Vv - 0.5) * math.pi
        R = np.stack([np.cos(el) * np.cos(phi), np.cos(el) * np.sin(phi), np.sin(el)], -1).reshape(-1, 3)
        out = np.zeros((len(R), 3))
        a2 = max(rough, 0.05) ** 4
        for c0 in range(0, len(R), 512):
            nl = np.clip(R[c0:c0 + 512] @ src_d.T, -1.0, 1.0)
            nh2 = np.clip((1.0 + nl) * 0.5, 1e-6, 1.0)
            wgt = (np.clip(nl, 0.0, None) / (4.0 * np.sqrt(nh2)) * src_w[None, :]
                   * (a2 / (math.pi * (nh2 * (a2 - 1.0) + 1.0) ** 2)))
            out[c0:c0 + 512] = (wgt @ src_L) / np.maximum(wgt.sum(1), 1e-12)[:, None]
        self.pref = out.reshape(th, tw, 3)

    def irradiance(self, N):
        return np.clip(_sh9(N) @ self.coef, 1e-4, None)

    def response(self, N, V, albedo, vao, spec_factor, split=False):
        """Linear RGB (n, 3) of the fleece with albedo (3,) x vertex colour vao (n,), KHR_materials_specular factor
        spec_factor (F0 = 0.04 x it, F90 = it), for unit normals N facing the viewer and view vectors V.
        split: (diffuse, specular) instead of their sum (the vertex colour multiplies the diffuse part only)."""
        r = self.rough
        dotNV = np.clip(np.sum(N * V, 1), 0.0, 1.0)
        R = -V + 2.0 * dotNV[:, None] * N
        R = _norm(R + (N - R) * r ** 4)                         # r187: mix(reflect, normal, pow4(roughness))
        rad = _lookup_dir(self.pref, R)
        E = self.irradiance(N)
        fa, fb = _dfg(r, dotNV)
        F0, F90 = 0.04 * spec_factor, spec_factor
        FssEss = F0 * fa + F90 * fb
        Ems = 1.0 - (fa + fb)
        Favg = F0 + (1.0 - F0) / 21.0
        Fms = FssEss * Favg / (1.0 - Ems * Favg)
        T = FssEss + Fms * Ems
        diff = np.asarray(albedo, np.float64)[None, :] * np.asarray(vao, np.float64)[:, None] * (1.0 - T)[:, None] * E
        spec = rad * FssEss[:, None] + (Fms * Ems)[:, None] * E
        return (diff, spec) if split else diff + spec


def fleece_material_params(base_tex_lin_mean):
    """(albedo linear RGB, KHR specular factor) of the fleece as three.js gets it BEFORE the headroom: the texture's
    mean albedo converted env -> subject (x ENV_E_FRONT, build_character) and the web calibration gain
    (calibration/material_gains.json, applied by build_character), Specular IOR Level x mean(ENV_E_FRONT) x 2."""
    gain = np.ones(3)
    try:
        if C.MATERIAL_GAINS.exists():
            import json
            gain = np.asarray(json.loads(C.MATERIAL_GAINS.read_text()).get(C.MAT_HOODIE, [1.0, 1.0, 1.0]), np.float64)
    except Exception as e:      # the model then assumes no gain (the diffuse/specular balance shifts by the gain)
        C.degraded(PREFIX, f'could not read {C.MATERIAL_GAINS.name} for the fleece model', e)
    albedo = np.asarray(base_tex_lin_mean, np.float64) * np.asarray(C.ENV_E_FRONT) * gain
    spec = 2.0 * FLEECE_SPECULAR * float(np.mean(C.ENV_E_FRONT))
    return albedo, spec


def photo_lum_map(sigma=FLEECE_PHOTO_SIGMA):
    """(photo luminance, linear, smoothed within the fleece pixels; support weight 0..1). Fleece pixels: the photo's
    hoodie mask, and its tee mask where it is not the black tee itself (on Kyle's left the tee mask covers the hood
    lining against the neck: fleece-coloured, L ~30, vs the tee's L < 21); no skin, hair, drawstrings, eyelets, aglets
    or bright pixels."""
    ph = C.srgb_to_linear(C.photo())
    lum = ph @ np.array([0.2126, 0.7152, 0.0722])
    tee_black = (C.read_mask('tee') > 0.5) & (lum < C.srgb_to_linear(21.0 / 255.0))
    valid = (C.read_mask('hoodie') > 0.5) | ((C.read_mask('tee') > 0.5) & ~tee_black)
    valid &= ~(C.read_mask('skin') > 0.5) & ~(C.read_mask('hair') > 0.5)
    valid &= lum < C.srgb_to_linear(110.0 / 255.0)
    bg = ~(C.read_mask('person') > 0.5)                  # the outline's rim (round 11, FLEECE_PHOTO_RIM_PX)
    for _ in range(FLEECE_PHOTO_RIM_PX):
        g = bg.copy()
        g[1:] |= bg[:-1]
        g[:-1] |= bg[1:]
        g[:, 1:] |= bg[:, :-1]
        g[:, :-1] |= bg[:, 1:]
        bg = g
    valid &= ~bg
    H_, W_ = lum.shape
    yy, xx = np.mgrid[0:H_, 0:W_] + 0.5
    L = C.landmarks()['hoodie']
    for side in ('R', 'L'):                      # drawstrings, eyelets and aglets are not fleece shading
        gx, gy = L[f'grommet_{side}']
        valid &= np.hypot(xx - gx, yy - gy) > 15.0
        pts = np.asarray([tuple(L[f'grommet_{side}'])] + list(CORD_PX[side]) + list(AGLET_PX[side]), np.float64)
        for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
            d = np.array([x1 - x0, y1 - y0])
            ll = max(np.hypot(*d), 1e-6)
            t = np.clip(((xx - x0) * d[0] + (yy - y0) * d[1]) / ll ** 2, 0, 1)
            valid &= np.hypot(xx - (x0 + t * d[0]), yy - (y0 + t * d[1])) > 9.0
    w = valid.astype(np.float64)
    ws = C.gaussian_blur(w, sigma)
    ls = C.gaussian_blur(lum * w, sigma) / np.maximum(ws, 1e-6)
    return ls, ws


def photo_chroma_map(sigma=FLEECE_TINT_SIGMA):
    """(photo chroma, linear RGB / luminance, smoothed within the fleece pixels (H, W, 3); support weight 0..1).
    The same fleece pixels as photo_lum_map, less FLEECE_TINT_EDGE px of the mask's rim."""
    ph = C.srgb_to_linear(C.photo())
    lw = np.array([0.2126, 0.7152, 0.0722])
    lum = ph @ lw
    _, wph = photo_lum_map(2.0)                              # fleece pixels (smoothed fraction) of the luminance map
    inner = C.gaussian_blur((C.read_mask('hoodie') > 0.5).astype(np.float64), FLEECE_TINT_EDGE / 2.5) > 0.97
    w = ((wph > 0.9) & inner).astype(np.float64)
    ws = C.gaussian_blur(w, sigma)
    rgb = C.gaussian_blur(ph * w[..., None], sigma) / np.maximum(ws, 1e-6)[..., None]
    return rgb / np.maximum(rgb @ lw, 1e-6)[..., None], ws


def _scene_object_tris(name):
    """World-space (V, T) of an existing mesh object (evaluated), or None."""
    if not HAVE_BPY:
        return None
    ob = bpy.data.objects.get(name)
    if ob is None or ob.type != 'MESH':
        return None
    dg = bpy.context.evaluated_depsgraph_get()
    ev = ob.evaluated_get(dg)
    me = ev.to_mesh()
    V = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get('co', V)
    mw = np.asarray(ob.matrix_world)
    V = (np.c_[V.reshape(-1, 3), np.ones(len(me.vertices))] @ mw.T)[:, :3]
    me.calc_loop_triangles()
    T = np.empty(len(me.loop_triangles) * 3, np.int64)
    me.loop_triangles.foreach_get('vertices', T)
    ev.to_mesh_clear()
    return V, T.reshape(-1, 3)


def _tris(F):
    return np.asarray([(f[0], f[k], f[k + 1]) for f in F for k in range(1, len(f) - 1)], np.int64)


def scene_bvh(parts, extra_objects=()):
    """BVH of the clothing parts [(V, faces)] plus existing scene objects (the head, the eyes)."""
    Vs, Ts, off = [], [], 0
    for V, F in parts:
        Vs.append(np.asarray(V, np.float64))
        Ts.append(_tris(F) + off)
        off += len(V)
    found = []
    for name in extra_objects:
        t = _scene_object_tris(name)
        if t is not None:
            Vs.append(t[0])
            Ts.append(t[1] + off)
            off += len(t[0])
            found.append(name)
    bvh = BVHTree.FromPolygons([tuple(v) for v in np.vstack(Vs)], np.vstack(Ts).tolist())
    return bvh, found


def camera_visibility(bvh, P, tol=0.0012):
    """(n,) bool: the photo camera sees the points P (the first hit along its ray is within tol of the point)."""
    from mathutils import Vector
    cam = Vector(C.CAM_CHAR)
    uv, _ = C.project(P)
    out = np.zeros(len(P), bool)
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < C.IMG_W - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < C.IMG_H - 1)
    D = P - C.CAM_CHAR
    dist = np.linalg.norm(D, axis=1)
    D = D / dist[:, None]
    for i in np.nonzero(inside)[0]:
        hit = bvh.ray_cast(cam, Vector(D[i]), float(dist[i]) + 0.01)
        if hit[0] is not None and abs(hit[3] - dist[i]) <= tol:
            out[i] = True
    return out


def vertex_ao_estimate(bvh, P, N, sel=None, rays=FLEECE_AO[0], dist=FLEECE_AO[1], strength=FLEECE_AO[2]):
    """The vertex AO build_character bakes into the fleece's COLOR_0 (Cycles AO, distance 0.10, x strength 0.65),
    estimated with cosine-weighted rays against bvh (the hair is not built yet: within +-0.04 of the bake, p5-p95).
    sel: indices to compute (others 1). Deterministic."""
    from mathutils import Vector
    out = np.ones(len(P))
    idx = np.arange(len(P)) if sel is None else np.asarray(sel)
    rng = np.random.default_rng(SEED + 11)
    u1, u2 = rng.random(rays), rng.random(rays)
    r = np.sqrt(u1)
    D = np.stack([r * np.cos(2 * np.pi * u2), r * np.sin(2 * np.pi * u2), np.sqrt(1 - u1)], -1)
    for i in idx:
        n = N[i]
        a = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        t1 = _norm(np.cross(n, a))
        t2 = np.cross(n, t1)
        dirs = D[:, :1] * t1 + D[:, 1:2] * t2 + D[:, 2:3] * n
        o = Vector(P[i] + n * 0.0005)
        hits = sum(1 for dd in dirs if bvh.ray_cast(o, Vector(dd), dist)[0] is not None)
        out[i] = 1.0 - strength * hits / rays
    return out


class FleeceShade:
    """The fleece's relative shade from the photo (see FLEECE_HEADROOM): rel = c * photo luminance / U at points the
    photo camera sees, U = FleeceIBL's response (former material, vertex AO estimate) for the point's normal and view."""

    def __init__(self, bvh, albedo, spec):
        self.bvh = bvh
        self.albedo = np.asarray(albedo, np.float64)
        self.spec = float(spec)
        self.ibl = FleeceIBL()
        self.lum, self.wph = photo_lum_map()
        self.c = None

    def evaluate(self, P, N, vao, two_sided=True, facing=FLEECE_FACING, tol=0.0012):
        """Per point: (photo / U ratio t (nan where the photo has no say), weight 0..1 (support x facing), visible,
        U, projected uv, n.v). N: shading normals (flipped toward the camera, as the double-sided material does; with
        two_sided False, points facing away are not ray-cast: a closed surface hides them)."""
        P = np.asarray(P, np.float64)
        V = _norm(C.CAM_CHAR[None] - P)
        N = _norm(np.asarray(N, np.float64))
        nv0 = np.sum(N * V, 1)
        N = np.where((nv0 < 0)[:, None], -N, N)
        dotNV = np.sum(N * V, 1)
        cand = np.ones(len(P), bool) if two_sided else nv0 > -0.02
        vis = np.zeros(len(P), bool)
        vis[cand] = camera_visibility(self.bvh, P[cand], tol)
        uv, _ = C.project(P)
        U = self.ibl.response(N, V, self.albedo, vao, self.spec) @ np.array([0.2126, 0.7152, 0.0722])
        t = np.full(len(P), np.nan)
        w = np.zeros(len(P))
        if vis.any():
            q = uv[vis]
            wph = C.sample_bilinear(self.wph[..., None], q)[:, 0]
            lum = C.sample_bilinear(self.lum[..., None], q)[:, 0]
            edge = np.minimum(np.minimum(q[:, 0], C.IMG_W - q[:, 0]), np.minimum(q[:, 1], C.IMG_H - q[:, 1]))
            ok = (wph >= FLEECE_PHOTO_MIN_W) & (edge >= FLEECE_FRAME_PX)
            tv = np.where(ok, lum / np.maximum(U[vis], 1e-6), np.nan)
            t[vis] = tv
            w[vis] = np.where(ok, sstep(facing[0], facing[1], dotNV[vis]), 0.0)
        return t, w, vis, U, uv, dotNV

    def normalize(self, t, w, U, uv, dotNV):
        """c: the fleece body (photo rows >= FLEECE_BODY_ROWS) keeps its former mean (pixel-weighted: n.v)."""
        sel = np.isfinite(t) & (w > 0.99) & (uv[:, 1] >= FLEECE_BODY_ROWS)
        if sel.sum() < 200:
            raise RuntimeError(f'fleece shade: only {sel.sum()} body samples seen by the photo')
        a = dotNV[sel]
        self.c = float(np.sum(a * U[sel]) / np.sum(a * t[sel] * U[sel]))
        return self.c

    def chroma_tint(self, P, N, vao, tol=0.0012):
        """Per-vertex RGB multiplier of the fleece's diffuse colour (1 where the photo has no say): brings the colour
        the IBL gives each point to the photo's smoothed chroma there, at the same luminance (see FLEECE_TINT_*)."""
        P = np.asarray(P, np.float64)
        V = _norm(C.CAM_CHAR[None] - P)
        N = _norm(np.asarray(N, np.float64))
        N = np.where((np.sum(N * V, 1) < 0)[:, None], -N, N)
        dotNV = np.sum(N * V, 1)
        tint = np.ones((len(P), 3))
        vis = camera_visibility(self.bvh, P, tol)
        if not vis.any():
            return tint
        uv, _ = C.project(P)
        cmap, cw = photo_chroma_map()
        q = uv[vis]
        sup = C.sample_bilinear(cw, q)
        chroma = C.sample_bilinear(cmap, q)
        diff, spec = self.ibl.response(N[vis], V[vis], self.albedo, vao[vis], self.spec, split=True)
        lw = np.array([0.2126, 0.7152, 0.0722])
        lum = (diff + spec) @ lw
        want = (chroma * lum[:, None] - spec) / np.maximum(diff, 1e-9)       # diffuse x want + specular = photo chroma
        want = np.clip(want, *FLEECE_TINT_RANGE)
        edge = np.minimum(np.minimum(q[:, 0], C.IMG_W - q[:, 0]), np.minimum(q[:, 1], C.IMG_H - q[:, 1]))
        wgt = sstep(FLEECE_TINT_MIN_W, 0.9, sup) * sstep(*FLEECE_TINT_FACING, dotNV[vis]) * (edge >= FLEECE_FRAME_PX)
        tint[vis] = 1.0 + wgt[:, None] * (want - 1.0)
        return tint

    def rel(self, t, w, fallback):
        """Relative shade: c * t where the photo decides (w = 1), fading to fallback with w; clipped."""
        r = np.where(np.isfinite(t), self.c * np.nan_to_num(t), 1.0)
        out = fallback + np.clip(w, 0.0, 1.0) * (r - fallback)
        return np.clip(out, FLEECE_REL_FLOOR, FLEECE_HEADROOM)


def _grid_sample(G, s):
    """Values on an (nP, nT, ...) vertex grid (wrapping in phi = axis 0) at s x its density: the hood's shade region,
    rows = profile ((nT - 1) s + 1), columns = phi (nP s + 1, the last one = the first). Bilinear (the GPU
    interpolates the corner UVs linearly over each half of a small quad: the same points to well under a texel)."""
    G = np.asarray(G, np.float64)
    nP, nT = G.shape[:2]
    ci = np.arange(nP * s + 1) / s
    rj = np.arange((nT - 1) * s + 1) / s
    i0 = np.floor(ci).astype(int)
    fi = ci - i0
    i0 %= nP
    i1 = (i0 + 1) % nP
    j0 = np.minimum(np.floor(rj).astype(int), nT - 2)
    fj = rj - j0
    ex = (slice(None), slice(None)) + (None,) * (G.ndim - 2)
    A = G[i0][:, j0]
    B = G[i1][:, j0]
    Cc = G[i0][:, j0 + 1]
    D = G[i1][:, j0 + 1]
    fi2 = fi[:, None][ex]
    fj2 = fj[None, :][ex]
    out = (A * (1 - fi2) + B * fi2) * (1 - fj2) + (Cc * (1 - fi2) + D * fi2) * fj2
    return np.swapaxes(out, 0, 1)                 # (rows, cols, ...)


def hood_fleece_shade(fs, Vh, Nh, vao_h, geo_shade, s=HOOD_SHADE_OVERSAMPLE):
    """The hood's shade region ((nT - 1) s + 1 rows x nP s + 1 columns, s texels per grid step): per texel the
    photo's relative shade where the photo camera sees the hood (FleeceShade), Hood.shade where it does not; seen but
    masked texels (drawstrings, eyelets, hair strands, skin edges) are filled from the photo-shaded neighbours (wraps
    in phi); one light smoothing pass."""
    nP, nT = geo_shade.shape
    P = _grid_sample(np.asarray(Vh).reshape(nP, nT, 3), s)
    N = _norm(_grid_sample(np.asarray(Nh).reshape(nP, nT, 3), s))
    ao = _grid_sample(np.asarray(vao_h).reshape(nP, nT), s)
    geo = _grid_sample(geo_shade, s)
    R, Cn = geo.shape
    t, w, vis, U, uv, dotNV = fs.evaluate(P.reshape(-1, 3), N.reshape(-1, 3), ao.ravel(), facing=HOOD_FACING,
                                          tol=HOOD_VIS_TOL)
    rel = fs.rel(t, w, geo.ravel()).reshape(R, Cn)
    seen = (np.isfinite(t) & (w > 0)).reshape(R, Cn)[:, :-1]
    hole = vis.reshape(R, Cn)[:, :-1] & ~seen
    f = rel[:, :-1].copy()                                            # one period in phi (the last column repeats)
    g0 = geo[:, :-1]
    Pg = P[:, :-1]
    # nearest seen value and the 3D path length to it, over the texel grid (wraps in phi)
    val = np.where(seen, f, np.nan)
    dist = np.where(seen, 0.0, np.inf)
    shifts = ((1, 0), (-1, 0), (0, 1), (0, -1))
    step = {}
    for dr, dc in shifts:
        Q = np.roll(Pg, (dr, dc), (0, 1))
        dd = np.linalg.norm(Pg - Q, axis=-1)
        if dr == 1:
            dd[0] = np.inf
        if dr == -1:
            dd[-1] = np.inf
        step[(dr, dc)] = dd
    for _ in range(600):
        changed = False
        for dr, dc in shifts:
            nd = np.roll(dist, (dr, dc), (0, 1)) + step[(dr, dc)]
            nv = np.roll(val, (dr, dc), (0, 1))
            better = (nd < dist - 1e-12) & ~seen
            if better.any():
                dist = np.where(better, nd, dist)
                val = np.where(better, nv, val)
                changed = True
        if not changed:
            break
    # holes (seen by the camera but masked in the photo: drawstrings, eyelets, hair strands, skin edges) take the
    # nearest photo value; the unseen hood fades from it to the geometric model over ~FLEECE_FILL_MM
    reach = np.isfinite(val)
    decay = np.exp(-np.where(np.isfinite(dist), dist, 1.0) / (FLEECE_FILL_MM / 1000.0))
    unseen = ~seen & ~hole & reach
    f = np.where(hole & reach, val, f)
    fill = g0 + (np.nan_to_num(val) - g0) * decay
    fill = np.where(g0 < 0.999, np.minimum(fill, g0), fill)        # the modelled cavities stay in shadow
    f = np.where(unseen, fill, f)
    pad = np.concatenate([f[:, -1:], f, f[:, :1]], 1)                # soften the photo / model seams (wraps in phi)
    pad = np.concatenate([pad[:1], pad, pad[-1:]], 0)
    f = (4 * pad[1:-1, 1:-1] + pad[:-2, 1:-1] + pad[2:, 1:-1] + pad[1:-1, :-2] + pad[1:-1, 2:]) / 8.0
    out = np.concatenate([f, f[:, :1]], 1)
    print(f'[hoodie] hood shade: {seen.sum()} of {seen.size} texels from the photo, {hole.sum()} filled; '
          f'rel {np.percentile(out, 5):.2f}..{np.percentile(out, 95):.2f} (p5..p95), max {out.max():.2f}')
    return np.clip(out, FLEECE_REL_FLOOR, FLEECE_HEADROOM)


def rasterize_layout(st, tris, n):
    """Texels (n x n, row 0 = top: t = 1) covered by the triangles of a UV layout. st (m, 2) per corner in [0, 1]^2,
    tris (k, 3) corner indices. Returns (tri index per texel or -1, barycentrics (n, n, 3))."""
    tri_of = -np.ones((n, n), np.int64)
    bary = np.zeros((n, n, 3))
    best = np.full((n, n), -np.inf)
    xy = np.stack([st[:, 0] * n - 0.5, (1.0 - st[:, 1]) * n - 0.5], -1)       # texel-centre coordinates
    for k, (a, b, c) in enumerate(tris):
        pa, pb, pc = xy[a], xy[b], xy[c]
        x0 = max(int(np.floor(min(pa[0], pb[0], pc[0]))), 0)
        x1 = min(int(np.ceil(max(pa[0], pb[0], pc[0]))), n - 1)
        y0 = max(int(np.floor(min(pa[1], pb[1], pc[1]))), 0)
        y1 = min(int(np.ceil(max(pa[1], pb[1], pc[1]))), n - 1)
        if x1 < x0 or y1 < y0:
            continue
        gy, gx = np.mgrid[y0:y1 + 1, x0:x1 + 1]
        v0, v1 = pb - pa, pc - pa
        den = v0[0] * v1[1] - v1[0] * v0[1]
        if abs(den) < 1e-12:
            continue
        dx, dy = gx - pa[0], gy - pa[1]
        l1 = (dx * v1[1] - v1[0] * dy) / den
        l2 = (v0[0] * dy - dx * v0[1]) / den
        l0 = 1.0 - l1 - l2
        m = np.minimum(np.minimum(l0, l1), l2)
        ins = (m > -0.02) & (m > best[gy, gx])
        if not ins.any():
            continue
        yy, xx = gy[ins], gx[ins]
        best[yy, xx] = m[ins]
        tri_of[yy, xx] = k
        bary[yy, xx] = np.stack([l0[ins], l1[ins], l2[ins]], -1)
    bary = np.clip(bary, 0.0, None)
    bary /= np.maximum(bary.sum(-1, keepdims=True), 1e-12)
    return tri_of, bary


def body_fleece_shade(fs, V, N, vao, faces, st_corner, n=BODY_SHADE_PX):
    """The body's shade region (n x n texels of its UVShade layout): per texel, the photo's relative shade where the
    photo camera sees it (FleeceShade), elsewhere the nearest seen values (per vertex, spread over the mesh) fading to
    1 over ~FLEECE_FILL_MM; gutters filled from the nearest covered texels. Returns (rel image, stats)."""
    F = [tuple(f) for f in faces]
    tris, corners = [], []
    k = 0
    for f in F:
        for j in range(1, len(f) - 1):
            tris.append((f[0], f[j], f[j + 1]))
            corners.append((k, k + j, k + j + 1))
        k += len(f)
    tris = np.asarray(tris, np.int64)
    corners = np.asarray(corners, np.int64)
    tri_of, bary = rasterize_layout(np.asarray(st_corner, np.float64), corners, n)
    cov = tri_of >= 0
    tk = tri_of[cov]
    b = bary[cov]
    vi = tris[tk]                                                     # (m, 3) vertex indices
    P = np.einsum('mk,mkd->md', b, V[vi])
    Nt = _norm(np.einsum('mk,mkd->md', b, N[vi]))
    ao = np.einsum('mk,mk->m', b, vao[vi])
    t, w, vis, U, uv, dotNV = fs.evaluate(P, Nt, ao, two_sided=False)
    if fs.c is None:
        fs.normalize(t, w, U, uv, dotNV)
    good = np.isfinite(t) & (w > 0)
    rel_photo = fs.rel(t, w, 1.0)                                      # faded to 1 toward the silhouette
    # per-vertex values of the seen texels (barycentric-weighted), spread over the mesh to the unseen texels
    nv = len(V)
    acc = np.zeros(nv)
    wsum = np.zeros(nv)
    for j in range(3):
        np.add.at(acc, vi[good, j], b[good, j] * rel_photo[good])
        np.add.at(wsum, vi[good, j], b[good, j])
    known = wsum > 0.5
    val = np.where(known, acc / np.maximum(wsum, 1e-9), np.nan)
    E = mesh_edges(tris)
    elen = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1)
    dist = np.where(known, 0.0, np.inf)
    for _ in range(200):                                              # graph distance (m) to the seen region
        nd = dist.copy()
        np.minimum.at(nd, E[:, 0], dist[E[:, 1]] + elen)
        np.minimum.at(nd, E[:, 1], dist[E[:, 0]] + elen)
        if np.array_equal(nd, dist):
            break
        dist = nd
    f = val.copy()
    for _ in range(300):                                              # nearest seen values (diffusion into the rest)
        miss = ~np.isfinite(f)
        if not miss.any():
            break
        s = np.zeros(nv)
        c = np.zeros(nv)
        ok = np.isfinite(f)
        np.add.at(s, E[:, 0], np.where(ok[E[:, 1]], f[E[:, 1]], 0.0))
        np.add.at(c, E[:, 0], ok[E[:, 1]])
        np.add.at(s, E[:, 1], np.where(ok[E[:, 0]], f[E[:, 0]], 0.0))
        np.add.at(c, E[:, 1], ok[E[:, 0]])
        upd = miss & (c > 0)
        if not upd.any():
            break
        f[upd] = s[upd] / c[upd]
    f = np.where(np.isfinite(f), f, 1.0)
    decay = np.exp(-np.where(np.isfinite(dist), dist, 1.0) / (FLEECE_FILL_MM / 1000.0))
    vfill = 1.0 + (f - 1.0) * decay
    rel_fill = np.einsum('mk,mk->m', b, vfill[vi])
    rel = np.where(good, rel_photo, rel_fill)
    img = np.ones((n, n))
    img[cov] = rel
    # gutters: covered texels' values pushed outward (a few rings), the rest of the region stays 1
    filled = cov.copy()
    for _ in range(8):
        pad = np.pad(np.where(filled, img, 0.0), 1)
        cnt = np.pad(filled.astype(float), 1)
        ssum = pad[:-2, 1:-1] + pad[2:, 1:-1] + pad[1:-1, :-2] + pad[1:-1, 2:]
        csum = cnt[:-2, 1:-1] + cnt[2:, 1:-1] + cnt[1:-1, :-2] + cnt[1:-1, 2:]
        upd = ~filled & (csum > 0)
        img[upd] = ssum[upd] / csum[upd]
        filled |= upd
    stats = dict(texels=int(cov.sum()), seen=int(good.sum()), c=round(fs.c, 4),
                 rel_seen_p5_p95=[round(float(np.percentile(rel[good], 5)), 3), round(float(np.percentile(rel[good], 95)), 3)])
    print(f'[hoodie] body shade: {cov.sum()} texels ({cov.mean() * 100:.0f} % of the region), {good.sum()} from the photo, '
          f'c {fs.c:.3f}, rel {stats["rel_seen_p5_p95"]} (p5, p95 seen)')
    return img, stats


# ============================================================================ cords + metal
def tube_mesh(C_pts, radius, sides, twist_per_m=0.0, braid_amp=0.0, braid_period=0.004, cap_end=True,
              cap_start=False, u_tile=1.0, v_tile=0.02):
    """Sweep a circle along a polyline with parallel-transport frames. radius may be per-point."""
    Cp = np.asarray(C_pts, np.float64)
    n = len(Cp)
    rad = np.broadcast_to(np.asarray(radius, np.float64), (n,))
    T = np.gradient(Cp, axis=0)
    T = _norm(T)
    ref = np.array([0.0, -1.0, 0.0]) if abs(T[0, 1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    N = _norm(np.cross(T[0], ref))
    Ns = [N]
    for i in range(1, n):
        v = np.cross(T[i - 1], T[i])
        s = np.linalg.norm(v)
        if s > 1e-9:
            ax = v / s
            ang = math.asin(min(1.0, s))
            Nn = Ns[-1]
            Nn = Nn * math.cos(ang) + np.cross(ax, Nn) * math.sin(ang) + ax * (ax @ Nn) * (1 - math.cos(ang))
        else:
            Nn = Ns[-1]
        Nn = _norm(Nn - (Nn @ T[i]) * T[i])
        Ns.append(Nn)
    N = np.array(Ns)
    B = np.cross(T, N)
    s = arclen(Cp)
    ang = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    verts = []
    for i in range(n):
        th = ang + twist_per_m * s[i]
        rr = rad[i] * (1 + braid_amp * np.cos(2 * th - 2 * np.pi * s[i] / braid_period))
        ring = Cp[i] + rr[:, None] * (np.cos(th)[:, None] * N[i] + np.sin(th)[:, None] * B[i])
        verts.append(ring)
    V = np.vstack(verts)
    faces, uvs = [], []
    for i in range(n - 1):
        for k in range(sides):
            k2 = (k + 1) % sides
            faces.append((i * sides + k, i * sides + k2, (i + 1) * sides + k2, (i + 1) * sides + k))
            uvs.extend([(k / sides * u_tile, s[i] / v_tile), ((k + 1) / sides * u_tile, s[i] / v_tile),
                        ((k + 1) / sides * u_tile, s[i + 1] / v_tile), (k / sides * u_tile, s[i + 1] / v_tile)])
    V = list(V)
    if cap_end:
        ci = len(V)
        V.append(Cp[-1] + T[-1] * rad[-1] * 0.35)
        base = (n - 1) * sides
        for k in range(sides):
            k2 = (k + 1) % sides
            faces.append((base + k, base + k2, ci))
            uvs.extend([(0.5, 0.5), (0.5, 0.5), (0.5, 0.5)])
    if cap_start:
        ci = len(V)
        V.append(Cp[0] - T[0] * rad[0] * 0.3)
        for k in range(sides):
            k2 = (k + 1) % sides
            faces.append((k2, k, ci))
            uvs.extend([(0.5, 0.5), (0.5, 0.5), (0.5, 0.5)])
    return np.asarray(V), faces, np.asarray(uvs)


def ring_mesh(center, normal, r_in, r_out, height, segs=32, prof_n=10):
    """Grommet: a rounded ring (torus-like, flattened), axis = normal. Vertex i * prof_n + k: ring angle i,
    cross-section angle k (both wrap)."""
    n = _norm(np.asarray(normal, np.float64))
    a = _norm(np.cross(n, np.array([0.0, 0.0, 1.0])) if abs(n[2]) < 0.9 else np.cross(n, [1.0, 0, 0]))
    b = np.cross(n, a)
    rc = 0.5 * (r_in + r_out)
    w = 0.5 * (r_out - r_in)
    t = np.linspace(0, 2 * np.pi, prof_n, endpoint=False)
    # rounded cross-section: superellipse in (radial, axial)
    cr = w * np.sign(np.cos(t)) * np.abs(np.cos(t)) ** 0.7
    ca = 0.5 * height * np.sign(np.sin(t)) * np.abs(np.sin(t)) ** 0.7 + 0.25 * height
    ang = np.linspace(0, 2 * np.pi, segs, endpoint=False)
    V = []
    for th in ang:
        radial = np.cos(th) * a + np.sin(th) * b
        for k in range(prof_n):
            V.append(center + (rc + cr[k]) * radial + ca[k] * n)
    faces = []
    for i in range(segs):
        i2 = (i + 1) % segs
        for k in range(prof_n):
            k2 = (k + 1) % prof_n
            faces.append((i * prof_n + k, i2 * prof_n + k, i2 * prof_n + k2, i * prof_n + k2))
    return np.asarray(V), faces


def vertex_normals(V, faces):
    """Area-weighted vertex normals of a polygon mesh (fan-triangulated), following the face winding."""
    V = np.asarray(V, np.float64)
    N = np.zeros_like(V)
    for f in faces:
        f = list(f)
        for k in range(1, len(f) - 1):
            n = np.cross(V[f[k]] - V[f[0]], V[f[k + 1]] - V[f[0]])
            for i in (f[0], f[k], f[k + 1]):
                N[i] += n
    return _norm(N)


def grid_corners(faces, n_a, n_b, wrap_a, wrap_b, index):
    """Per-corner (row, col) atlas coordinates for faces over a regular vertex grid.
    index(v) -> (a, b) grid indices (a = column, b = row); ('cap', b) for a fan centre (its column is the mean of
    the face's other corners, row b); None -> (-1, -1) (white). A face that wraps around in a (b) gets n_a (n_b)
    instead of 0 on its wrapped corners, so the atlas region carries one duplicated column (row) and the
    interpolation never sweeps across the region."""
    out = []
    for f in faces:
        ab = [index(v) for v in f]
        grid = [c for c in ab if c is not None and c[0] != 'cap']
        a_s = [c[0] for c in grid]
        b_s = [c[1] for c in grid]
        fix_a = bool(wrap_a and a_s and (max(a_s) - min(a_s) > 1))
        fix_b = bool(wrap_b and b_s and (max(b_s) - min(b_s) > 1))
        fixed = [((n_a if fix_a and a == 0 else a), (n_b if fix_b and b == 0 else b)) for a, b in grid]
        for c in ab:
            if c is None:
                out.append((-1.0, -1.0))
            elif c[0] == 'cap':
                out.append((float(c[1]), float(np.mean([a for a, _ in fixed]))))
            else:
                a, b = c
                out.append((float(n_b if fix_b and b == 0 else b), float(n_a if fix_a and a == 0 else a)))
    return np.asarray(out, np.float64)


class OcclusionAtlas:
    """glTF occlusion map for the clothing (see OCC_ATLAS): the fleece body's shade region (its own UV layout,
    BODY_SHADE_PX square, top left) and, in the column to its right, rectangular regions of per-vertex values (one
    texel per vertex of a regular grid); gutters edge-extended for the mip chain. A reserved white corner block serves
    anything without a region (nothing on the fleece: its unshaded level is 1 / FLEECE_HEADROOM, see neutral_uv)."""

    def __init__(self, w=OCC_W, h=OCC_H, gutter=OCC_GUTTER, body_px=BODY_SHADE_PX):
        self.w, self.h, self.g = w, h, gutter
        self.img = np.ones((h, w), np.float64)
        self.white_uv = ((2.5) / w, 1.0 - 2.5 / h)        # inside the reserved white 2g x 2g corner block
        self.body = (3 * gutter, gutter, body_px)          # x0, y0, size of the body region
        self.x_min = 3 * gutter + body_px + 2 * gutter     # small regions: shelves in the column right of it
        self.x, self.y, self.shelf = self.x_min, gutter, 0
        if self.x_min + 64 > w or gutter + body_px + gutter > h:
            raise ValueError(f'occlusion atlas {w}x{h} too small for a {body_px} px body region')

    def alloc(self, rows, cols):
        g = self.g
        if self.x + cols + g > self.w:
            self.x = self.x_min
            self.y += self.shelf + 2 * g
            self.shelf = 0
        if self.y + rows + g > self.h or self.x + cols + g > self.w:
            raise ValueError(f'occlusion atlas full ({rows}x{cols})')
        x0, y0 = self.x, self.y
        self.x += cols + 2 * g
        self.shelf = max(self.shelf, rows)
        return x0, y0

    def body_uv(self, st):
        """Body layout coordinates (s, t) in [0, 1]^2 (t = 1 at the region's top row) -> atlas UVs."""
        x0, y0, n = self.body
        st = np.asarray(st, np.float64)
        return np.stack([(x0 + st[:, 0] * n) / self.w, 1.0 - (y0 + (1.0 - st[:, 1]) * n) / self.h], -1)

    def put_body(self, values):
        """values (n, n): the body region's texels (row 0 = top), gutters edge-extended."""
        x0, y0, n = self.body
        g = self.g
        v = np.clip(np.asarray(values, np.float64), 0.0, 1.0)
        self.img[y0 - g:y0 + n + g, x0 - g:x0 + n + g] = np.pad(v, g, mode='edge')

    def neutral_uv(self, value):
        """UV of a small constant block (allocated once per value): the fleece's unshaded level."""
        if not hasattr(self, '_neutral'):
            self._neutral = {}
        key = round(float(value), 6)
        if key not in self._neutral:
            x0, y0 = self.put(np.full((4, 4), value))
            self._neutral[key] = ((x0 + 2.0) / self.w, 1.0 - (y0 + 2.0) / self.h)
        return self._neutral[key]

    def put(self, values):
        """values (rows, cols) in 0..1 -> region origin (x0, y0)."""
        v = np.clip(np.asarray(values, np.float64), 0.0, 1.0)
        rows, cols = v.shape
        x0, y0 = self.alloc(rows, cols)
        g = self.g
        self.img[y0 - g:y0 + rows + g, x0 - g:x0 + cols + g] = np.pad(v, g, mode='edge')
        return x0, y0

    def update(self, x0, y0, values):
        """Rewrite a region put() earlier (same shape)."""
        v = np.clip(np.asarray(values, np.float64), 0.0, 1.0)
        rows, cols = v.shape
        g = self.g
        self.img[y0 - g:y0 + rows + g, x0 - g:x0 + cols + g] = np.pad(v, g, mode='edge')

    def uv(self, x0, y0, rc):
        """(row, col) per corner (float, texel units inside the region) -> UVs; (-1, -1) -> the white texel."""
        rc = np.asarray(rc, np.float64)
        u = (x0 + rc[:, 1] + 0.5) / self.w
        v = 1.0 - (y0 + rc[:, 0] + 0.5) / self.h
        white = rc[:, 0] < 0
        u[white], v[white] = self.white_uv
        return np.stack([u, v], -1)

    def white(self, n):
        return np.tile(np.array(self.white_uv), (n, 1))

    def save(self):
        return C.save_png(C.tex_path(OCC_ATLAS), np.repeat(self.img[:, :, None], 3, axis=2))


def attach_occlusion_map(mat, image_path, uv_map):
    """Link an occlusion texture (R channel, UV map uv_map) into the glTF exporter's 'glTF Material Output' group
    (the same mechanism build_character uses for the skin and the eyes)."""
    nt = mat.node_tree
    name = 'glTF Material Output'
    ng = bpy.data.node_groups.get(name)
    if ng is None:
        ng = bpy.data.node_groups.new(name, 'ShaderNodeTree')
        ng.interface.new_socket(name='Occlusion', in_out='INPUT', socket_type='NodeSocketFloat')
    out = next(n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL')
    grp = nt.nodes.new('ShaderNodeGroup')
    grp.node_tree = ng
    grp.location = (out.location.x, out.location.y - 250)
    uvn = nt.nodes.new('ShaderNodeUVMap')
    uvn.uv_map = uv_map
    img = nt.nodes.new('ShaderNodeTexImage')
    img.image = C.load_image(str(image_path), 'Non-Color')
    img.interpolation = 'Linear'
    img.extension = 'EXTEND'
    sep = nt.nodes.new('ShaderNodeSeparateColor')
    nt.links.new(uvn.outputs['UV'], img.inputs['Vector'])
    nt.links.new(img.outputs['Color'], sep.inputs['Color'])
    nt.links.new(sep.outputs['Red'], grp.inputs['Occlusion'])
    mat['km_occlusion_map'] = OCC_ATLAS


# ============================================================================ textures
def _fft_band_noise(n, lo_px, hi_px, seed, aniso=(1.0, 1.0)):
    """Periodic (tileable) band-limited noise, zero mean, unit std. lo/hi = wavelength range in px."""
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((n, n))
    F = np.fft.fft2(w)
    fy = np.fft.fftfreq(n)[:, None] * aniso[1]
    fx = np.fft.fftfreq(n)[None, :] * aniso[0]
    f = np.sqrt(fx ** 2 + fy ** 2) + 1e-9
    lam = 1.0 / f
    lo, hi = np.log(lo_px), np.log(hi_px)
    x = (np.log(lam) - 0.5 * (lo + hi)) / max(0.5 * (hi - lo), 1e-3)
    filt = np.exp(-0.5 * x ** 2 * 2.0)
    out = np.real(np.fft.ifft2(F * filt))
    out -= out.mean()
    return out / (out.std() + 1e-12)


def make_textures(force=False):
    """Fleece base colour + normal (tileable, TILE_M per tile), tee rib normal, cord braid."""
    paths = {k: C.tex_path(f'{PREFIX}_{k}.png') for k in
             ('basecolor', 'normal', 'tee_normal', 'cord_basecolor', 'cord_normal')}
    n = 1024
    mm = TILE_M * 1000.0 / n          # mm per texel (0.146)
    # ---- fleece
    mottle = _fft_band_noise(n, 1.2 / mm, 4.0 / mm, SEED + 1)          # 1.2-4 mm heather
    speck = _fft_band_noise(n, 0.35 / mm, 1.0 / mm, SEED + 2)          # fine fibre speckle
    cloud = _fft_band_noise(n, 15 / mm, 50 / mm, SEED + 3)             # soft tonal variation
    hue = _fft_band_noise(n, 1.5 / mm, 6.0 / mm, SEED + 4)
    base = np.array(C.srgb_to_linear(np.array(HOODIE_ALBEDO_SRGB)))
    lum = 1.0 + 0.085 * mottle + 0.05 * speck + 0.035 * cloud
    pill = np.clip(speck - 2.2, 0, None) * 0.25 + np.clip(mottle - 2.0, 0, None) * 0.12   # light flecks
    lum = lum + pill
    col = base[None, None, :] * lum[:, :, None]
    col[:, :, 0] *= 1.0 + 0.025 * hue
    col[:, :, 2] *= 1.0 - 0.02 * hue
    make_textures.base_mean = col.reshape(-1, 3).mean(0)        # the fleece model's albedo (before the headroom)
    # x FLEECE_HEADROOM: the occlusion map carries 1 / FLEECE_HEADROOM where the photo leaves the fleece as it was
    srgb = C.linear_to_srgb(col * FLEECE_HEADROOM)
    if srgb.max() >= 1.0:
        raise ValueError(f'fleece albedo x FLEECE_HEADROOM clips ({srgb.max():.3f})')
    C.save_png(paths['basecolor'], srgb)
    # normal: fuzz + knit columns + mottle relief + soft fold detail
    fuzz = _fft_band_noise(n, 0.25 / mm, 0.8 / mm, SEED + 5)
    yy, xx = np.mgrid[0:n, 0:n]
    wale = 0.62 / mm      # wale spacing in texels -> rounded to divide n
    nw = max(1, round(n / wale))
    course = 0.55 / mm
    nc = max(1, round(n / course))
    knit = np.abs(np.sin(np.pi * (xx * nw / n + 0.5 * np.abs(((yy * nc / n) % 1.0) - 0.5))))
    folds = _fft_band_noise(n, 20 / mm, 60 / mm, SEED + 6)
    height = 0.55 * fuzz + 0.15 * knit + 0.35 * mottle + 2.0 * folds
    nm = C.height_to_normal(height, strength=0.18)
    # shipped at half size (512^2, 0.29 mm per texel): the 2x2 mean of the 1024^2 map's vectors = its mip 1, which is
    # all the GPU samples at the photo framing (~0.46 mm per pixel) and nearly all at 0.6 m (~0.23 mm per pixel);
    # 1/4 of the bytes (the near-lossless WebP of this noise-like map was 1.19 MB)
    v = nm * 2.0 - 1.0
    v = v.reshape(n // 2, 2, n // 2, 2, 3).mean((1, 3))
    nm = _norm(v) * 0.5 + 0.5
    C.save_png(paths['normal'], nm)
    # ---- tee rib (u around the neck, v across the collar): ribs along v, period ~2.2 mm
    m = 256
    TEE_TILE_MM = 50.0
    tmm = TEE_TILE_MM / m
    ty, tx = np.mgrid[0:m, 0:m]
    nrib = round(TEE_TILE_MM / 2.2)
    rib = np.cos(2 * np.pi * tx * nrib / m)
    tfz = _fft_band_noise(m, 0.3 / tmm, 1.0 / tmm, SEED + 7)
    C.save_png(paths['tee_normal'], C.height_to_normal(1.0 * rib + 0.25 * tfz, strength=0.9))
    # ---- cord braid: u around (1 tile = full circumference), v along (1 tile = CORD_TILE_MM)
    hgt = cord_braid_height()
    ch, cw = hgt.shape
    # physical slopes (the texel is CORD_CIRC_MM / cw around, CORD_TILE_MM / ch along): yarn relief CORD_RELIEF_MM
    hmm = hgt * CORD_RELIEF_MM
    gx = (np.roll(hmm, -1, 1) - np.roll(hmm, 1, 1)) * 0.5 / (CORD_CIRC_MM / cw)
    gy = (np.roll(hmm, -1, 0) - np.roll(hmm, 1, 0)) * 0.5 / (CORD_TILE_MM / ch)
    nrm = np.dstack([-gx, gy, np.ones_like(hmm)])
    nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)
    C.save_png(paths['cord_normal'], nrm * 0.5 + 0.5)
    cbase = np.array(C.srgb_to_linear(np.array(CORD_ALBEDO_SRGB)))
    # braid contrast: lit crests, near-black holes between the yarns (photo: L p10/p90 24/46 along the cords, ~2.5x
    # the high-pass energy of the v1 texture); the mean factor stays at the v1 texture's (the cord colour is calibrated)
    shade = CORD_SHADE_FLOOR + hgt ** CORD_SHADE_GAMMA
    shade *= CORD_SHADE_MEAN / shade.mean()
    ccol = cbase[None, None, :] * shade[:, :, None]
    C.save_png(paths['cord_basecolor'], C.linear_to_srgb(ccol))
    return paths


def cord_braid_height():
    """Plain (1 over 1) diamond braid of CORD_STRANDS + CORD_STRANDS yarns at ~45 deg: rows = along the cord
    (CORD_TILE_MM per tile, CORD_REPEATS diamonds), columns = around (full circumference). 0 in the holes, ~1 on the
    yarn crests; plied fibres run along each yarn."""
    cw, ch = CORD_TEX
    cy_, cx_ = np.mgrid[0:ch, 0:cw]
    u = (cx_ + 0.5) / cw
    v = (cy_ + 0.5) / ch
    a1 = u * CORD_STRANDS + v * CORD_REPEATS
    a2 = u * CORD_STRANDS - v * CORD_REPEATS
    i1, i2 = np.floor(a1), np.floor(a2)
    f1, f2 = a1 - i1, a2 - i2
    top = ((i1 + i2) % 2) == 0
    fa = np.where(top, f1, f2)              # across the visible yarn (its own family's coordinate)
    fb = np.where(top, f2, f1)              # along it
    # the visible yarn: rounded across (neighbouring yarns touch: its sides stay mid-dark), dipping where it passes
    # under the crossing yarns; a small dark hole at every crossing corner (the photo's grid of holes)
    yarn = 0.45 + 0.55 * np.sin(np.pi * fa) ** 0.5
    along = 0.6 + 0.4 * np.sin(np.pi * fb) ** 0.6
    d = np.hypot(np.minimum(f1, 1 - f1), np.minimum(f2, 1 - f2))
    hgt = yarn * along * (1.0 - 0.9 * np.exp(-0.5 * (d / 0.16) ** 2))
    # plies: 3 twisted fibre bundles per yarn, slanted across it
    plies = 0.5 + 0.5 * np.cos(2 * np.pi * (3.0 * fa + 0.8 * fb))
    hgt = hgt * (0.9 + 0.1 * plies)
    rng_n = _fft_band_noise(cw, 2, 10, SEED + 8)
    hgt = hgt + 0.05 * np.tile(rng_n, (ch // cw + 1, 1))[:ch, :cw]
    return np.clip(hgt, 0.0, None)


# ============================================================================ vertex groups
def bone_weights(P, frame: Frame, kind: str, body=None, edges=None):
    """Smooth skinning weights by position. Returns {bone: (N,) weights} normalised.
    hoodie: sleeve membership from the implicit body (torso vs sleeve distance), so the split
    follows the real (flared, yawed) armhole; spine/chest blend centred on their joint (z 1.30)."""
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    W = {}
    if kind in ('cords', 'metal'):
        W[C.BONE_CHEST] = np.ones(len(P))
        return W
    chest = sstep(1.18, 1.42, z)
    W[C.BONE_SPINE] = 1.0 - chest
    W[C.BONE_CHEST] = chest.copy()
    if kind == 'hoodie':
        Q, t, sr, sl = body.parts(P)
        arm_total = np.zeros(len(P))
        for sgn, ds, bs, ba in ((1, sl, C.BONE_SHOULDER_L, C.BONE_UPPERARM_L), (-1, sr, C.BONE_SHOULDER_R, C.BONE_UPPERARM_R)):
            other = sr if sgn == 1 else sl
            m = 1.0 / (1.0 + np.exp(-(t - ds - 0.002) / ARM_BLEND_W))   # 1 on the sleeve, 0 on the torso
            m = m * (ds < other + 0.02)                            # this side's sleeve only
            m = m * sstep(0.02, 0.10, sgn * Q[:, 0])
            if edges is not None and ARM_BLEND_SMOOTH > 0:
                # spread the sleeve/torso split over the surface around the armpit crease (~2-3 cm):
                # far from the crease the sleeve keeps full arm weight, the crease no longer tears
                m = laplacian_smooth(m[:, None], edges, iters=ARM_BLEND_SMOOTH, lam=0.5)[:, 0]
            # top of the sleeve cap and the shoulder line ride partly on the shoulder bone
            cap = sstep(1.36, 1.46, z)
            yoke = sstep(0.07, 0.16, sgn * Q[:, 0]) * sstep(1.38, 1.46, z) * (1 - m)
            W[ba] = m * (1 - 0.5 * cap)
            W[bs] = m * 0.5 * cap + 0.6 * yoke
            arm_total += W[ba] + W[bs]
        scale = np.clip(1.0 - arm_total, 0.0, 1.0)
        W[C.BONE_SPINE] *= scale
        W[C.BONE_CHEST] *= scale
    if kind in ('hood', 'tee'):
        r, phi, _ = frame.cyl(P)
        rn = frame.neck_radius_eff(phi, z)
        # the neck skin's own neck weight at this height (head.py: chest below ~NECK_BASE, neck above):
        # the collar must move with the skin it hugs or a neck turn pushes the skin through it
        ez = frame.spec['eye_mid'][2]
        wz = 1.0 - C.smoothstep(ez - 0.170, ez - 0.205, z)
        if kind == 'tee':
            wn = wz * sstep(0.030, 0.008, r - rn)              # collar ~ the skin's weight, gone 30 mm into the bib
            near = sstep(0.030, 0.008, r - rn)
        else:
            near = sstep(0.030, 0.006, r - rn)
            wn = 0.5 * np.maximum(wz, 0.6) * near              # hood inner wall: half way, fading across the lip
        W[C.BONE_NECK] = wn
        if kind == 'hood':
            for sgn, bs in ((1, C.BONE_SHOULDER_L), (-1, C.BONE_SHOULDER_R)):
                W[bs] = 0.3 * sstep(0.09, 0.15, sgn * (x - frame.axis[0])) * (1 - near)
        rest = np.clip(1.0 - sum(v for k, v in W.items() if k not in (C.BONE_SPINE, C.BONE_CHEST)), 0, 1)
        W[C.BONE_CHEST] = rest
        W[C.BONE_SPINE] = np.zeros(len(P))
    tot = sum(W.values())
    tot = np.maximum(tot, 1e-6)
    return {k: v / tot for k, v in W.items() if np.any(v > 1e-3)}


def add_vertex_groups(obj, weights, offset=0):
    n_total = len(obj.data.vertices)
    for bone, w in weights.items():
        vg = obj.vertex_groups.get(bone) or obj.vertex_groups.new(name=bone)
        q = np.round(np.clip(w, 0, 1) * 200).astype(int)
        for level in np.unique(q):
            if level == 0:
                continue
            idx = (np.nonzero(q == level)[0] + offset).tolist()
            vg.add(idx, float(level) / 200.0, 'REPLACE')


# ============================================================================ build
def _mesh_object(name, V, faces, uvs, mat, col):
    me = C.mesh_from_arrays(name, V, [tuple(int(i) for i in f) for f in faces], uvs=uvs, materials=[mat])
    return C.object_from_mesh(name, me, col)


def _unfold(me, field, rounds=4):
    """Decimated body: faces whose normal opposes the implicit field's gradient are folded over (they
    render as dark specks with a double-sided material). Relax their vertices (and one ring around)
    along the surface and re-project them onto it, a few rounds. Topology is unchanged."""
    nv = len(me.vertices)
    V = np.empty(nv * 3)
    me.vertices.foreach_get('co', V)
    V = V.reshape(-1, 3)
    me.calc_loop_triangles()
    T = np.empty(len(me.loop_triangles) * 3, np.int64)
    me.loop_triangles.foreach_get('vertices', T)
    T = T.reshape(-1, 3)
    E = mesh_edges(T)
    e = 5e-4

    def flipped(V):
        c = V[T].mean(1)
        n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
        g = np.stack([(field(c + np.array([e, 0, 0])) - field(c - np.array([e, 0, 0]))),
                      (field(c + np.array([0, e, 0])) - field(c - np.array([0, e, 0]))),
                      (field(c + np.array([0, 0, e])) - field(c - np.array([0, 0, e])))], -1)
        return np.einsum('ij,ij->i', n, g) < 0
    n0 = int(flipped(V).sum())
    cz = None
    for _ in range(rounds):
        cz = V[T].mean(1)
        bad = flipped(V) & (cz[:, 2] > 1.10) & (np.abs(cz[:, 0]) > 0.12)     # arm/torso junction only
        if not bad.any():
            break
        sel = np.zeros(nv, bool)
        sel[T[bad].ravel()] = True
        ring = sel[E[:, 0]] | sel[E[:, 1]]
        sel[E[ring].ravel()] = True
        Vs = laplacian_smooth(V, E, iters=3, lam=0.6, fixed=~sel)
        Vs[sel] = project_to_surface(Vs[sel], field, iters=3)
        V = Vs
    n1 = int(flipped(V).sum())
    me.vertices.foreach_set('co', V.astype(np.float32).ravel())
    me.update()
    print(f'[hoodie] body faces against the surface normal: {n0} -> {n1}')


def _decimate_and_unwrap(name, V, Q, target_tris, col, field=None):
    """Body: create, decimate (collapse), unfold flipped faces, smart-UV at world scale;
    return arrays (V, faces, loop uvs, loop shade-layout uvs). The shade layout (the body's region of the occlusion
    atlas, UVShade) is the same smart projection packed again with wider island margins (BODY_SHADE_MARGIN: the
    region's mip chain), in [0, 1]^2."""
    me = C.mesh_from_arrays(name + '_tmp', V, [tuple(q) for q in Q.tolist()])
    ob = C.object_from_mesh(name + '_tmp', me, col)
    ratio = min(1.0, target_tris / (2.0 * len(Q)))
    mod = ob.modifiers.new('dec', 'DECIMATE')
    mod.decimate_type = 'COLLAPSE'
    mod.ratio = ratio
    mod.use_collapse_triangulate = True
    dg = bpy.context.evaluated_depsgraph_get()
    me2 = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    bpy.data.objects.remove(ob)
    bpy.data.meshes.remove(me)
    if field is not None:
        _unfold(me2, field)
    ob2 = C.object_from_mesh(name + '_dec', me2, col)
    # smart UV project (edit-mode operator)
    vl = bpy.context.view_layer
    prev_active = vl.objects.active
    prev_sel = [o for o in bpy.context.selected_objects]
    for o in prev_sel:
        o.select_set(False)
    vl.objects.active = ob2
    ob2.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.smart_project(angle_limit=math.radians(55.0), island_margin=0.002, area_weight=0.0,
                             correct_aspect=True, scale_to_bounds=False)
    bpy.ops.object.mode_set(mode='OBJECT')
    ob2.data.uv_layers.active.name = 'UVMap'
    shade_layer = ob2.data.uv_layers.new(name='UVShade')
    ob2.data.uv_layers.active = shade_layer
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.smart_project(angle_limit=math.radians(55.0), island_margin=BODY_SHADE_MARGIN, area_weight=0.0,
                             correct_aspect=True, scale_to_bounds=False)
    bpy.ops.object.mode_set(mode='OBJECT')
    ob2.select_set(False)
    for o in prev_sel:
        o.select_set(True)
    vl.objects.active = prev_active
    m = ob2.data
    nv = len(m.vertices)
    Vd = np.empty(nv * 3)
    m.vertices.foreach_get('co', Vd)
    Vd = Vd.reshape(-1, 3)
    nl = len(m.loops)
    loops = np.empty(nl, np.int32)
    m.loops.foreach_get('vertex_index', loops)
    starts = np.empty(len(m.polygons), np.int32)
    tots = np.empty(len(m.polygons), np.int32)
    m.polygons.foreach_get('loop_start', starts)
    m.polygons.foreach_get('loop_total', tots)
    uv = np.empty(nl * 2)
    m.uv_layers['UVMap'].data.foreach_get('uv', uv)
    uv = uv.reshape(-1, 2)
    uv_shade = np.empty(nl * 2)
    m.uv_layers['UVShade'].data.foreach_get('uv', uv_shade)
    uv_shade = uv_shade.reshape(-1, 2)
    if uv_shade.min() < -1e-4 or uv_shade.max() > 1.0001:
        raise ValueError(f'body shade layout outside [0, 1]: {uv_shade.min():.4f}..{uv_shade.max():.4f}')
    faces = [tuple(loops[s:s + t]) for s, t in zip(starts, tots)]
    # world scale: UV area vs 3D area over all faces
    a3 = 0.0
    auv = 0.0
    for s, t in zip(starts, tots):
        p = Vd[loops[s:s + t]]
        q = uv[s:s + t]
        for k in range(1, t - 1):
            a3 += 0.5 * np.linalg.norm(np.cross(p[k] - p[0], p[k + 1] - p[0]))
            e1, e2 = q[k] - q[0], q[k + 1] - q[0]
            auv += 0.5 * abs(e1[0] * e2[1] - e1[1] * e2[0])
    scale = math.sqrt(a3 / max(auv, 1e-12)) / TILE_M
    uv = uv * scale
    bpy.data.objects.remove(ob2)
    bpy.data.meshes.remove(me2)
    return Vd, faces, uv, np.clip(uv_shade, 0.0, 1.0)


def orient_grid_faces(V, faces, uvs, sel_mask, center_fn):
    """Flip ALL faces (keeping the winding consistent) if most selected faces point toward
    center_fn(face centre). uvs are per-corner (4 per face)."""
    F = np.asarray(faces)
    p0, p1, p2, p3 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]], V[F[:, 3]]
    n = np.cross(p1 - p0, p2 - p0) + np.cross(p2 - p0, p3 - p0)
    c = 0.25 * (p0 + p1 + p2 + p3)
    ref = np.array([center_fn(ci) for ci in c[sel_mask]])
    vote = np.einsum('ij,ij->i', n[sel_mask], c[sel_mask] - ref)
    uv = np.asarray(uvs).reshape(len(F), 4, 2)
    if np.mean(vote > 0) < 0.5:
        F = F[:, ::-1]
        uv = uv[:, ::-1]
    return [tuple(int(i) for i in f) for f in F], uv.reshape(-1, 2)


def orient_tube_faces(V, faces, uvs, axis_pts):
    """Flip all faces of a tube/ring if their normals point toward the nearest axis point."""
    F = [list(f) for f in faces]
    quads = [f for f in F if len(f) == 4]
    P = np.asarray(V)
    vote = 0
    A = np.asarray(axis_pts)
    for f in quads[::7]:
        p = P[f]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        c = p.mean(0)
        a = A[np.argmin(np.linalg.norm(A - c, axis=1))]
        vote += 1 if n @ (c - a) > 0 else -1
    if vote >= 0:
        return faces, uvs
    out_f = [tuple(reversed(f)) for f in F]
    if uvs is None:
        return out_f, None
    out_uv = []
    k = 0
    for f in F:
        n_ = len(f)
        out_uv.extend(list(np.asarray(uvs[k:k + n_])[::-1]))
        k += n_
    return out_f, np.asarray(out_uv)


def build(collection=None, expect_head=True):
    """Create KM_Hoodie, KM_Tee, KM_Cords, KM_Metal in the current scene. Returns {name: object}.
    expect_head: KM_Head is in the scene (build_character builds it first): its neck shapes the collar and the hood
    lip and it occludes the fleece from the photo camera; without it that is a degraded build (C.degraded)."""
    t_start = time.time()
    col = collection or bpy.context.scene.collection
    frame = Frame()
    if expect_head and frame.neck_table is None:
        C.degraded(PREFIX, f'{C.OBJ_HEAD} is not in the scene: the tee collar, the hood lip and the hood clearance '
                           f'follow the nominal neck ellipses, and the head does not occlude the fleece shading')
    body = BodyField(frame)
    tex = make_textures()

    # ---------------- geometry (numpy)
    Vb, Qb = build_body_arrays(frame, body)
    hood = Hood(frame, body)
    Vh, Fh, UVh = hood.mesh()
    warp = SilhouetteWarp([Vb, Vh], [Qb, Fh], frame.L)
    Vb = warp.apply(Vb)
    Vh = warp.apply(Vh)
    print('[hoodie] warp dR/dL px at rows 950/1050/1150/1300/1440:',
          [(round(warp.dR[r], 1), round(warp.dL[r], 1)) for r in (950, 1050, 1150, 1300, 1440)])

    # ---------------- materials (the fleece and tee name their UV map: the occlusion atlas uses a second one)
    # the fleece's albedo (texture) and specular are FLEECE_HEADROOM x the calibrated look; its occlusion map brings
    # them back down (1 / FLEECE_HEADROOM) except where the photo is brighter (see FLEECE_HEADROOM)
    m_hood = C.pbr_material(C.MAT_HOODIE, base_color_tex=tex['basecolor'], normal_tex=tex['normal'],
                            normal_strength=1.0, roughness=FLEECE_ROUGH,
                            specular_level=FLEECE_SPECULAR * FLEECE_HEADROOM, double_sided=True, uv_map='UVMap')
    m_hood['km_fleece_headroom'] = FLEECE_HEADROOM
    m_tee = C.pbr_material(C.MAT_TEE, base_color=tuple(C.srgb_to_linear(np.array(TEE_ALBEDO_SRGB))),
                           normal_tex=tex['tee_normal'], normal_strength=0.6, roughness=0.85,
                           specular_level=0.3, double_sided=True, uv_map='UVMap')
    atlas = OcclusionAtlas()
    m_cord = C.pbr_material(C.MAT_CORD, base_color_tex=tex['cord_basecolor'], normal_tex=tex['cord_normal'],
                            normal_strength=1.0, roughness=0.85, specular_level=0.3, uv_map='UVMap')
    # metal: F0 per vertex (COLOR_0 'metal_f0' x white factor), already in subject units (see METAL_AGLET_F0)
    m_metal = C.pbr_material(C.MAT_METAL, base_color=(1.0, 1.0, 1.0), vertex_color='metal_f0', metallic=1.0,
                             roughness=METAL_ROUGHNESS, specular_level=0.5)
    m_metal['km_subject_converted'] = True

    # ---------------- hoodie object (body decimated + hood)
    Vbd, Fbd, UVbd, STbd = _decimate_and_unwrap(C.OBJ_HOODIE, Vb, Qb, BODY_TRIS, col,
                                                field=lambda P: body(warp.unapply(P)))
    Fh_list = [tuple(int(i) for i in f) for f in Fh]
    # orient the hood sheet as a whole (consistent winding): the outer wall faces away from the
    # neck axis
    Fh_list2, UVh2 = orient_grid_faces(Vh, Fh_list, UVh, hood.outer_face_mask,
                                       lambda c: np.array([frame.axis[0], frame.axis[1], c[2]]))
    nb = len(Vbd)
    V_all = np.vstack([Vbd, Vh])
    F_all = [tuple(int(i) for i in f) for f in Fbd] + [tuple(i + nb for i in f) for f in Fh_list2]
    UV_all = np.vstack([UVbd, np.vstack(UVh2)])
    # occlusion atlas UVs: the body's own region (its shade layout), the hood grid (one texel per vertex), the bands
    # a constant block at the unshaded level; values (relative shade / FLEECE_HEADROOM) are written further down
    K = FLEECE_HEADROOM
    nP, nT = hood.R.shape[:2]
    hshade = hood.shade()                         # geometric model: where the photo camera does not see the hood
    so = HOOD_SHADE_OVERSAMPLE
    hx0, hy0 = atlas.put(_grid_sample(hshade, so) / K)
    atlas.put_body(np.full((BODY_SHADE_PX, BODY_SHADE_PX), 1.0 / K))
    rc = grid_corners(Fh_list2, nP, nT, True, False, lambda v: (v // nT, v % nT))
    UVS_all = np.vstack([atlas.body_uv(STbd), atlas.uv(hx0, hy0, rc * so)])
    neutral = np.asarray(atlas.neutral_uv(1.0 / K))
    bands = build_rib_bands(body)
    band_ranges = []
    for name, Vr, Fr, UVr in bands:
        off = len(V_all)
        band_ranges.append((name, off, len(Vr)))
        V_all = np.vstack([V_all, Vr])
        F_all += [tuple(int(i) + off for i in f) for f in Fr]
        UV_all = np.vstack([UV_all, UVr])
        UVS_all = np.vstack([UVS_all, np.tile(neutral, (len(UVr), 1))])
    me = C.mesh_from_arrays(C.OBJ_HOODIE, V_all, F_all, uvs={'UVMap': UV_all, 'UVShade': UVS_all}, materials=[m_hood])
    ob_hood = C.object_from_mesh(C.OBJ_HOODIE, me, col)
    Wb = bone_weights(Vbd, frame, 'hoodie', body, edges=poly_edges(Fbd))
    Wh = bone_weights(Vh, frame, 'hood')
    add_vertex_groups(ob_hood, Wb, 0)
    add_vertex_groups(ob_hood, Wh, nb)
    for name, off, n in band_ranges:
        bone = C.BONE_SPINE if name == 'hem' else (C.BONE_UPPERARM_L if name == 'cuff1' else C.BONE_UPPERARM_R)
        add_vertex_groups(ob_hood, {bone: np.ones(n)}, off)

    # ---------------- tee
    Vt, Ft, UVt, tinfo = build_tee(frame)
    jj = np.tile(np.arange(TEE_ROWS - 1), len(Ft) // (TEE_ROWS - 1))
    Ft, UVt = orient_grid_faces(Vt, [tuple(f) for f in Ft], UVt, jj >= TEE_ROWS - 7,
                                lambda c: c - np.array([0.0, 0.0, 0.05]))
    me = C.mesh_from_arrays(C.OBJ_TEE, Vt, Ft, uvs=UVt, materials=[m_tee])
    ob_tee = C.object_from_mesh(C.OBJ_TEE, me, col)
    add_vertex_groups(ob_tee, bone_weights(Vt, frame, 'tee'))

    # ---------------- cords + metal (placed on the final hoodie surface)
    bvh = BVHTree.FromPolygons([tuple(v) for v in V_all], [list(f) for f in F_all])
    Vc, Fc, UVc, Vm, Fm, info = build_cords_metal(frame, bvh, atlas)
    me = C.mesh_from_arrays(C.OBJ_CORDS, Vc, Fc, uvs={'UVMap': UVc, 'UVShade': info.pop('cord_shade_uv')},
                           materials=[m_cord])
    ob_cords = C.object_from_mesh(C.OBJ_CORDS, me, col)
    add_vertex_groups(ob_cords, bone_weights(Vc, frame, 'cords'))
    me = C.mesh_from_arrays(C.OBJ_METAL, Vm, Fm, uvs=info.pop('metal_uv'), materials=[m_metal])
    f0 = info.pop('metal_f0')
    attr = me.color_attributes.new(name='metal_f0', type='BYTE_COLOR', domain='POINT')
    attr.data.foreach_set('color', np.c_[f0, np.ones(len(f0))].astype(np.float32).ravel())
    me.color_attributes.active_color = attr
    me.color_attributes.render_color_index = me.color_attributes.active_color_index
    ob_metal = C.object_from_mesh(C.OBJ_METAL, me, col)
    add_vertex_groups(ob_metal, bone_weights(Vm, frame, 'metal'))
    for ob in (ob_hood, ob_tee, ob_cords, ob_metal):
        ob['km_part'] = 'clothing'
    ob_metal['km_metal_info'] = str(info)

    # ---------------- fleece shading from the photo (see FLEECE_HEADROOM): body region, then the hood grid
    t0 = time.time()
    nrm = np.empty(len(ob_hood.data.vertices) * 3)
    ob_hood.data.vertex_normals.foreach_get('vector', nrm)       # what the GLB ships (smooth shading)
    nrm = nrm.reshape(-1, 3)
    bvh_scene, found = scene_bvh([(V_all, F_all), (Vt, Ft), (Vc, Fc), (Vm, Fm)], (C.OBJ_HEAD, C.OBJ_EYE_L, C.OBJ_EYE_R))
    nh = nb + len(Vh)
    vao = vertex_ao_estimate(bvh_scene, V_all, nrm, sel=np.arange(nh))
    albedo, spec = fleece_material_params(make_textures.base_mean)
    fs = FleeceShade(bvh_scene, albedo, spec)
    body_img, bstats = body_fleece_shade(fs, V_all[:nb], nrm[:nb], vao[:nb], Fbd, STbd)
    atlas.put_body(body_img / K)
    hrel = hood_fleece_shade(fs, V_all[nb:nh], nrm[nb:nh], vao[nb:nh], hshade, so)
    atlas.update(hx0, hy0, hrel / K)
    print(f'[hoodie] fleece shading: c {fs.c:.3f}, headroom {K}, occluders {found} ({time.time() - t0:.1f}s)')
    # fleece chroma (FLEECE_TINT_*): a per-vertex multiplier build_character.bake_vertex_ao folds into the AO colour
    tint = np.ones((len(ob_hood.data.vertices), 3))
    tint[:nh] = fs.chroma_tint(V_all[:nh], nrm[:nh], vao[:nh])
    attr = ob_hood.data.color_attributes.new(name=TINT_ATTR, type='FLOAT_COLOR', domain='POINT')
    attr.data.foreach_set('color', np.c_[tint, np.ones(len(tint))].astype(np.float32).ravel())
    print(f'[hoodie] fleece chroma tint: {int((np.abs(tint - 1).max(1) > 0.02).sum())} of {nh} vertices tinted, '
          f'R {tint[:nh, 0].min():.2f}..{tint[:nh, 0].max():.2f} G {tint[:nh, 1].min():.2f}..{tint[:nh, 1].max():.2f} '
          f'B {tint[:nh, 2].min():.2f}..{tint[:nh, 2].max():.2f}')

    # occlusion atlas (fleece shade, cord shade, metal reflection occlusion) -> glTF occlusion maps
    occ_path = atlas.save()
    attach_occlusion_map(m_hood, occ_path, 'UVShade')
    attach_occlusion_map(m_metal, occ_path, 'UVMap')
    attach_occlusion_map(m_cord, occ_path, 'UVShade')
    print(f'[hoodie] occlusion atlas {OCC_ATLAS} {atlas.w}x{atlas.h}: hood rel {hrel.min():.2f}..{hrel.max():.2f}, '
          f'body {bstats}, metal {info.get("aglet_occ_R")} / {info.get("eyelet_occ_R")}')
    print(f'[hoodie] build done in {time.time() - t_start:.1f}s')
    build.last = dict(frame=frame, body=body, hood=hood, warp=warp, metal_info=info, tee=tinfo,
                      hood_range=(nb, nh), band_ranges=band_ranges, fleece=dict(c=fs.c, body=bstats))
    return {C.OBJ_HOODIE: ob_hood, C.OBJ_TEE: ob_tee, C.OBJ_CORDS: ob_cords, C.OBJ_METAL: ob_metal}


def _hit(bvh, uv, offset=0.0):
    """Ray-cast photo pixels onto the hoodie; returns points (+offset along the normal) and normals."""
    from mathutils import Vector
    d = C.pixel_ray(np.atleast_2d(uv))
    P, N = [], []
    for k in range(len(d)):
        loc, nrm, idx, dist = bvh.ray_cast(Vector(C.CAM_CHAR), Vector(d[k]), 3.0)
        if loc is None:
            P.append(np.full(3, np.nan))
            N.append(np.array([0.0, -1.0, 0.0]))
            continue
        n = np.array(nrm)
        if n @ d[k] > 0:
            n = -n
        P.append(np.array(loc) + offset * n)
        N.append(n)
    return np.array(P), np.array(N)


def _push_out(bvh, P, clearance, skip_start=0.0, iters=3):
    """Move polyline points that sit closer than `clearance` (per point) to the fleece out along the surface
    normal (the cord path is ray-cast at sparse photo points and the channel bulge/stitch relief between
    them would swallow it). The first skip_start metres (inside the eyelet) are left alone."""
    from mathutils import Vector
    P = np.array(P, np.float64, copy=True)
    clearance = np.broadcast_to(np.asarray(clearance, np.float64), (len(P),))
    s = arclen(P)
    movable = s >= skip_start
    for _ in range(iters):
        amt = np.zeros(len(P))
        nrms = np.zeros_like(P)
        for i in np.nonzero(movable)[0]:
            loc, nrm, idx, d = bvh.find_nearest(Vector(P[i]), 0.02)
            if loc is None:
                continue
            nrm = np.array(nrm)                  # outward face normal (body and hood sheet are oriented)
            sd = (P[i] - np.array(loc)) @ nrm
            nrms[i] = nrm
            amt[i] = max(clearance[i] - sd, 0.0)
        if not (amt > 1e-5).any():
            break
        # spread the push to the neighbours so the cord bends instead of kinking
        spread = np.maximum(amt, 0.6 * np.maximum(np.r_[amt[1:], 0.0], np.r_[0.0, amt[:-1]]))
        P = P + (spread * movable)[:, None] * np.where(np.linalg.norm(nrms, axis=1, keepdims=True) > 0, nrms, 0.0)
    return P


def aglet_stations(a0, a1, R):
    """Aglet axis stations (points, radii) from a0 (top, in the cord crimp) to a1 (end of the rounded tip):
    a small inward lip at the top, a slight taper, a rounded tip. Returns (P, r, n_lip, n_tip)."""
    L = float(np.linalg.norm(a1 - a0))
    d = (a1 - a0) / L
    rt = 0.80 * R                                     # tip rounding radius
    s_body = list(np.linspace(0.0011, L - rt, 8))
    s = [0.0, 0.0004] + s_body
    r = [0.84 * R, R] + list(R * (1 - 0.06 * (np.asarray(s_body) / (L - rt)) ** 3))
    r_end = r[-1]
    tip = np.radians([28.0, 52.0, 72.0, 84.0])
    s += list(L - rt + rt * np.sin(tip))
    r += list(r_end * np.cos(tip))
    return a0[None] + np.asarray(s)[:, None] * d[None], np.asarray(r), 2, len(tip)


def tube_index(n, sides, cap_start, cap_end):
    """grid_corners index for tube_mesh(n points, sides): rows 0 = start cap, 1..n = rings, n + 1 = end cap."""
    ci_end = n * sides if cap_end else None
    ci_start = n * sides + (1 if cap_end else 0) if cap_start else None

    def index(v):
        if v == ci_end:
            return ('cap', n + 1)
        if v == ci_start:
            return ('cap', 0)
        return (v % sides, v // sides + 1)
    return index


def aglet_occlusion(V, N, axis):
    """Per-vertex reflection occlusion of an aglet (see AGLET_OCC_*): dark body and ends, one highlight line where
    the normal faces the camera turned AGLET_HL_DEG toward Kyle's right (photo left)."""
    a = _norm(axis)
    c = _norm(C.CAM_CHAR[None] - V)
    n_ax = N @ a
    n_p = _norm(N - n_ax[:, None] * a)
    c_p = _norm(c - (c @ a)[:, None] * a)
    left = _norm(np.cross(a[None], c_p))
    left = np.where((left[:, 0] < 0)[:, None], left, -left)            # toward -X: Kyle's right, photo left
    th = math.radians(AGLET_HL_DEG)
    tgt = _norm(c_p * math.cos(th) + left * math.sin(th))
    psi = np.degrees(np.arccos(np.clip(np.einsum('ij,ij->i', n_p, tgt), -1.0, 1.0)))
    side = sstep(0.75, 0.35, np.abs(n_ax))                            # fades out on the rounded tip
    occ = AGLET_OCC_BODY + (1.0 - AGLET_OCC_BODY) * np.exp(-0.5 * (psi / AGLET_OCC_SIGMA_DEG) ** 4) * side
    occ = np.where(np.abs(n_ax) > 0.85, AGLET_OCC_CAP, occ)
    f0 = AGLET_F0_BODY + (1.0 - AGLET_F0_BODY) * np.exp(-0.5 * (psi / AGLET_HL_SIGMA_DEG) ** 2) * side
    return occ, f0


def eyelet_occlusion(V, N, center, axis):
    """Per-vertex reflection occlusion of an eyelet ring: the face and the hole reflect the hood, the chin and the
    photographer (dark); the outer rounded edge of the upper arc, whose reflected view ray rises past them into the
    sky, keeps a thin lit crescent (photo: 1-2 px, from ~10 to 1 o'clock)."""
    a = _norm(axis)
    c = _norm(C.CAM_CHAR[None] - V)
    nc = np.einsum('ij,ij->i', N, c)
    rad = V - center[None]
    rad = _norm(rad - (rad @ a)[:, None] * a)                         # outward radial direction in the ring plane
    up = _norm(np.array([0.0, 0.0, 1.0]) - a[2] * a)
    nr = np.einsum('ij,ij->i', N, rad)
    ru = rad @ up
    front = sstep(0.0, 0.2, nc)
    wide = sstep(EYELET_OCC_OUT[0], EYELET_OCC_OUT[1], nr) * sstep(EYELET_OCC_ARC[0], EYELET_OCC_ARC[1], ru) * front
    thin = sstep(EYELET_HL_OUT[0], EYELET_HL_OUT[1], nr) * sstep(EYELET_HL_ARC[0], EYELET_HL_ARC[1], ru) * front
    return EYELET_OCC_BODY + (1.0 - EYELET_OCC_BODY) * wide, EYELET_F0_BODY + (1.0 - EYELET_F0_BODY) * thin


def eyelet_axis(gN, gP, max_deg=EYELET_TILT_MAX_DEG):
    """Eyelet axis: the fabric normal, turned toward the camera by up to max_deg (the photo shows both eyelets
    nearly face-on, ~21 x 20 px; where the modelled flap tilts up more, a fabric-normal ring reads as a flat oval)."""
    n = _norm(gN)
    c = _norm(C.CAM_CHAR - gP)
    ang = math.degrees(math.acos(float(np.clip(n @ c, -1.0, 1.0))))
    if ang < 1e-3:
        return n
    rot = min(0.6 * ang, max_deg)
    return _norm(_slerp(n, c, rot / ang))


def _slerp(a, b, t):
    om = math.acos(float(np.clip(a @ b, -1.0, 1.0)))
    if om < 1e-6:
        return a
    return (math.sin((1 - t) * om) * a + math.sin(t * om) * b) / math.sin(om)


def build_cords_metal(frame, bvh, atlas=None):
    """Drawstrings (photo-traced centrelines, braided tube) + metal (eyelet rings, aglets). With an atlas, the metal
    gets per-corner occlusion-atlas UVs (reflection occlusion, see OCC_ATLAS) in info['metal_uv']."""
    L = frame.L['hoodie']
    Vc_all, Fc_all, UVc_all = [], [], []
    Vm_all, Fm_all, Km_all, UVm_all = [], [], [], []
    UVcs_all = []
    info = {}
    cord_r = CORD_R
    for side in ('R', 'L'):
        g_px = np.array(L[f'grommet_{side}'], np.float64)
        gP, gN = _hit(bvh, g_px[None])
        gP, gN = gP[0], gN[0]
        # grommet ring flush on the fabric
        g_ax = eyelet_axis(gN, gP)
        g_c = gP - g_ax * 0.0002
        Vg, Fg = ring_mesh(g_c, g_ax, EYELET_R_IN, EYELET_R_OUT, 0.0016, segs=EYELET_SEGS, prof_n=EYELET_PROF)
        base = sum(len(v) for v in Vm_all)
        Vm_all.append(Vg)
        Fm_all += [tuple(i + base for i in f) for f in Fg]
        occ, f0s = eyelet_occlusion(Vg, vertex_normals(Vg, Fg), g_c, g_ax)
        Km_all.append(f0s[:, None] * np.asarray(METAL_EYELET_F0)[None])
        if atlas is not None:
            reg = np.empty((EYELET_PROF + 1, EYELET_SEGS + 1))
            grid = occ.reshape(EYELET_SEGS, EYELET_PROF).T            # rows = profile k, cols = ring angle i
            reg[:EYELET_PROF, :EYELET_SEGS] = grid
            reg[EYELET_PROF, :EYELET_SEGS] = grid[0]
            reg[:, EYELET_SEGS] = reg[:, 0]
            x0, y0 = atlas.put(reg)
            rc = grid_corners(Fg, EYELET_SEGS, EYELET_PROF, True, True, lambda v: (v // EYELET_PROF, v % EYELET_PROF))
            UVm_all.append(atlas.uv(x0, y0, rc))
            info[f'eyelet_occ_{side}'] = [round(float(occ.min()), 3), round(float(occ.max()), 3)]
        # cord centreline: out of the eyelet, then down the chest along the photo-traced centreline (CORD_PX)
        cord_px = densify_px([tuple(g_px)] + list(CORD_PX[side]), 10.0)
        cP, cN = _hit(bvh, cord_px, offset=cord_r + 0.0008)
        ok = ~np.isnan(cP[:, 0])
        cP = cP[ok]
        cN = cN[ok]
        start = gP - g_ax * 0.004                 # the cord leaves through the eyelet, along its axis
        out = gP + g_ax * 0.0035
        bend = out + np.array([0, 0, -0.006]) + g_ax * 0.0005
        ctrl = np.vstack([start, out, bend, cP[1:]])
        # aglet: the photo's bright metal (AGLET_PX); above it the cord narrows into a dark crimp
        aP, aN = _hit(bvh, np.asarray(AGLET_PX[side], np.float64), offset=AGLET_R + 0.0008)
        a_dir = _norm(aP[1] - aP[0])
        a_end = aP[1]
        ctrl = np.vstack([ctrl[ctrl[:, 2] > aP[0][2] + 0.004], aP[0] - a_dir * 0.0015, aP[0]])
        dense = catmull_rom(ctrl, [6] * (len(ctrl) - 1))
        dense = resample_polyline(dense, max(8, int(arclen(dense)[-1] / 0.0045)))
        # the last ~5 mm taper to just under the aglet radius (crimp) and end 0.5 mm inside the aglet
        tail = resample_polyline(np.vstack([dense[-2], dense[-1], aP[0] + a_dir * 0.0005]), 4)[1:]
        dense = np.vstack([dense[:-1], tail])
        s_end = arclen(dense)[-1] - arclen(dense)
        rad = cord_r - (cord_r - CORD_CRIMP_R) * sstep(0.0055, 0.0005, s_end)
        dense = _push_out(bvh, dense, rad + 0.0006, skip_start=0.007)
        Vt, Ft, UVt = tube_mesh(dense, rad, CORD_SIDES, twist_per_m=0.0, braid_amp=0.0,
                                cap_end=True, cap_start=False, u_tile=1.0, v_tile=CORD_TILE_MM / 1000.0)
        base = sum(len(v) for v in Vc_all)
        Vc_all.append(Vt)
        Fc_all += [tuple(i + base for i in f) for f in Ft]
        UVc_all.append(UVt)
        if atlas is not None:
            # the cord is in shadow where it leaves the eyelet (photo: L ~30 inside the ring, the open cord ~35-45)
            nn = len(dense)
            occ_s = CORD_OCC_EYELET + (1.0 - CORD_OCC_EYELET) * sstep(CORD_OCC_S[0], CORD_OCC_S[1], arclen(dense))
            reg = np.empty((nn + 2, CORD_SIDES + 1))
            reg[1:nn + 1, :] = occ_s[:, None]
            reg[0] = reg[1]
            reg[nn + 1] = reg[nn]
            x0, y0 = atlas.put(reg)
            rc = grid_corners(Ft, CORD_SIDES, nn + 2, True, False, tube_index(nn, CORD_SIDES, False, True))
            UVcs_all.append(atlas.uv(x0, y0, rc))
        # aglet: slim polished tube capping the cord, slight taper, rounded tip
        apts, arad, n_lip, n_tip = aglet_stations(aP[0], a_end, AGLET_R)
        Va, Fa, _ = tube_mesh(apts, arad, AGLET_SIDES, cap_end=True, cap_start=True)
        base = sum(len(v) for v in Vm_all)
        Vm_all.append(Va)
        Fm_all += [tuple(i + base for i in f) for f in Fa]
        n = len(apts)
        occ, f0s = aglet_occlusion(Va, vertex_normals(Va, Fa), a_end - aP[0])
        occ[:n_lip * AGLET_SIDES] = AGLET_OCC_CAP                      # the lip inside the crimp
        s_ax = np.repeat(arclen(apts), AGLET_SIDES)                    # the line starts below the crimp edge
        f0s[:n * AGLET_SIDES] = AGLET_F0_BODY + (f0s[:n * AGLET_SIDES] - AGLET_F0_BODY) * sstep(0.0008, 0.0026, s_ax)
        f0s[n * AGLET_SIDES:] = AGLET_F0_BODY                          # cap centres
        Km_all.append(f0s[:, None] * np.asarray(METAL_AGLET_F0)[None])
        if atlas is not None:
            reg = np.empty((n + 2, AGLET_SIDES + 1))
            reg[1:n + 1, :AGLET_SIDES] = occ[:n * AGLET_SIDES].reshape(n, AGLET_SIDES)
            reg[0, :] = AGLET_OCC_CAP
            reg[n + 1, :] = AGLET_OCC_CAP
            reg[1:n + 1, AGLET_SIDES] = reg[1:n + 1, 0]
            x0, y0 = atlas.put(reg)
            rc = grid_corners(Fa, AGLET_SIDES, n + 2, True, False, tube_index(n, AGLET_SIDES, True, True))
            UVm_all.append(atlas.uv(x0, y0, rc))
            info[f'aglet_occ_{side}'] = [round(float(occ.min()), 3), round(float(occ.max()), 3)]
        info[side] = dict(grommet=gP.round(4).tolist(), aglet_start=aP[0].round(4).tolist(),
                          aglet_end=a_end.round(4).tolist(), aglet_len_mm=round(float(np.linalg.norm(a_end - aP[0]) * 1000), 1))
    Vc = np.vstack(Vc_all)
    UVc = np.vstack(UVc_all)
    Vm = np.vstack(Vm_all)
    info['metal_f0'] = np.vstack(Km_all)                 # per metal vertex F0 (linear RGB)
    if atlas is not None:
        info['metal_uv'] = np.vstack(UVm_all)
        info['cord_shade_uv'] = np.vstack(UVcs_all)
    return Vc, Fc_all, UVc, Vm, Fm_all, info


# ============================================================================ previews / verification
def _preview_proxies(frame):
    """Temporary skin-coloured neck + grey head proxy (holdout-capable), not part of the deliverable."""
    objs = []
    ct, at, cb, ab = frame.ct, frame.at, frame.cb, frame.ab
    zs = np.linspace(cb[2] - 0.04, ct[2] + 0.04, 18)
    ang = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    V = []
    for z in zs:
        t = np.clip((z - cb[2]) / (ct[2] - cb[2]), 0, 1)
        c = cb + t * (ct - cb)
        a = ab + t * (at - ab)
        V += [(c[0] + a[0] * math.cos(q), c[1] + a[1] * math.sin(q), z) for q in ang]
    F = []
    n = len(ang)
    for i in range(len(zs) - 1):
        for k in range(n):
            k2 = (k + 1) % n
            F.append((i * n + k, i * n + k2, (i + 1) * n + k2, (i + 1) * n + k))
    skin = C.pbr_material('KM preview skin', base_color=tuple(C.srgb_to_linear(np.array([0.78, 0.52, 0.42]))),
                          roughness=0.55)
    me = C.mesh_from_arrays('KM_preview_neck', np.array(V), F, materials=[skin])
    objs.append(C.object_from_mesh('KM_preview_neck', me))
    # head proxy: cranium ellipsoid + jaw ellipsoid
    cen, axes = C.cranium(frame.spec)
    grey = C.pbr_material('KM preview head', base_color=(0.35, 0.3, 0.28), roughness=0.6)
    for name, c, ax in (('KM_preview_cranium', cen, axes),
                        ('KM_preview_jaw', frame.spec['eye_mid'] + np.array([0.0, 0.035, -0.075]),
                         np.array([0.066, 0.075, 0.07]))):
        uu = np.linspace(0, np.pi, 24)
        vv = np.linspace(0, 2 * np.pi, 40, endpoint=False)
        Vs = [(c[0] + ax[0] * math.sin(a) * math.cos(b), c[1] + ax[1] * math.sin(a) * math.sin(b),
               c[2] + ax[2] * math.cos(a)) for a in uu for b in vv]
        Fs = []
        m = len(vv)
        for i in range(len(uu) - 1):
            for k in range(m):
                k2 = (k + 1) % m
                Fs.append((i * m + k, (i + 1) * m + k, (i + 1) * m + k2, i * m + k2))
        me = C.mesh_from_arrays(name, np.array(Vs), Fs, materials=[grey])
        objs.append(C.object_from_mesh(name, me))
    return objs


def _subject_preview_materials(objs):
    """Preview only: environment-calibrated base colours x ENV_E_FRONT (and the specular level x its mean),
    like build_character.convert_material_to_subject but through a Mix node, so no texture files are
    written. Materials flagged km_subject_converted (the metal) are left as they are."""
    E = np.array(C.ENV_E_FRONT)
    mats = {s.material for o in objs.values() for s in o.material_slots if s.material}
    for m in mats:
        if m.get('km_subject_converted') or m.get('km_preview_converted'):
            continue
        nt = m.node_tree
        bsdf = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')
        sock = bsdf.inputs['Base Color']
        if sock.links:
            src = sock.links[0].from_socket
            mix = nt.nodes.new('ShaderNodeMix')
            mix.data_type = 'RGBA'
            mix.blend_type = 'MULTIPLY'
            mix.inputs['Factor'].default_value = 1.0
            nt.links.new(src, mix.inputs['A'])
            mix.inputs['B'].default_value = (*E, 1.0)
            nt.links.new(mix.outputs['Result'], sock)
        else:
            v = np.array(sock.default_value[:3])
            sock.default_value = (*(v * E), 1.0)
        if bsdf.inputs['Metallic'].default_value < 0.5:
            sl = bsdf.inputs['Specular IOR Level']
            sl.default_value = sl.default_value * float(E.mean())
        _preview_occlusion(m, bsdf)
        m['km_preview_converted'] = True


def _preview_occlusion(m, bsdf):
    """Preview only: the glTF occlusion map (the fleece's photo shade x 1 / FLEECE_HEADROOM, see OCC_ATLAS) scales
    the base colour and the specular level, as three.js's aoMap scales its image-based light (Cycles ignores it)."""
    nt = m.node_tree
    grp = next((n for n in nt.nodes if n.type == 'GROUP' and n.node_tree is not None
                and n.node_tree.name.startswith('glTF Material Output') and n.inputs.get('Occlusion') is not None
                and n.inputs['Occlusion'].is_linked), None)
    if grp is None:
        return
    occ = grp.inputs['Occlusion'].links[0].from_socket
    sock = bsdf.inputs['Base Color']
    mix = nt.nodes.new('ShaderNodeMix')
    mix.data_type = 'RGBA'
    mix.blend_type = 'MULTIPLY'
    mix.inputs['Factor'].default_value = 1.0
    if sock.links:
        nt.links.new(sock.links[0].from_socket, mix.inputs['A'])
    else:
        mix.inputs['A'].default_value = sock.default_value
    nt.links.new(occ, mix.inputs['B'])
    nt.links.new(mix.outputs['Result'], sock)
    sl = bsdf.inputs['Specular IOR Level']
    if not sl.is_linked:
        mul = nt.nodes.new('ShaderNodeMath')
        mul.operation = 'MULTIPLY'
        mul.inputs[0].default_value = sl.default_value
        nt.links.new(occ, mul.inputs[1])
        nt.links.new(mul.outputs[0], sl)


def _read_rgba(path):
    img = C.read_image(path)
    if img.shape[2] == 3:
        img = np.dstack([img, np.ones(img.shape[:2])])
    return img


def _metrics(render_path, out_dir, metal_info):
    """IoU vs masks, colour regions, landmark positions. Returns dict."""
    import json
    R = _read_rgba(render_path)
    ph = C.photo()
    alpha = R[..., 3]
    hm = C.read_mask('hoodie') > 0.5
    tm = C.read_mask('tee') > 0.5
    sk = C.read_mask('skin') > 0.5
    ha = C.read_mask('hair') > 0.5
    M = hm | tm
    A = alpha > 0.5
    rows = np.zeros_like(M)
    rows[901:, :] = True
    occl = sk | ha
    inter = (A & M & rows & ~occl).sum()
    union = ((A | M) & rows & ~occl).sum()
    iou = inter / max(union, 1)
    inter_raw = (A & M & rows).sum()
    union_raw = ((A | M) & rows).sum()
    out = {'iou_rows_gt900_excl_skin_hair': round(float(iou), 4),
           'iou_rows_gt900_raw': round(float(inter_raw / max(union_raw, 1)), 4)}
    # per-row extent errors
    errs = []
    for y in range(905, 1448, 4):
        xs = np.nonzero(A[y])[0]
        ms = np.nonzero(M[y])[0]
        if len(xs) and len(ms):
            errs.append((y, int(xs.min() - ms.min()), int(xs.max() - ms.max())))
    e = np.array(errs)
    out['extent_err_px_mean_abs_R_L'] = [round(float(np.abs(e[:, 1]).mean()), 2), round(float(np.abs(e[:, 2]).mean()), 2)]
    out['extent_err_px_max_abs_R_L'] = [int(np.abs(e[:, 1]).max()), int(np.abs(e[:, 2]).max())]
    # colour regions (sRGB 0..255), only where both photo mask and render agree, avoiding cords
    rgb = R[..., :3]
    regions = {
        'lit_hood_chest_R': (300, 460, 1150, 1330),
        'chest_mid': (500, 620, 1150, 1330),
        'chest_L': (660, 820, 1150, 1330),
        'hood_front_R': (420, 470, 1030, 1070),
        'hood_front_L': (650, 720, 1040, 1080),
        'shoulder_R': (150, 280, 1060, 1120),
        'shoulder_L': (840, 940, 1040, 1100),
        'arm_R': (40, 180, 1250, 1440),
        'arm_L': (900, 1020, 1250, 1440),
        'lower_mid': (300, 800, 1360, 1448),
    }
    cords = np.zeros_like(M)
    for side in ('R', 'L'):
        cpx = [tuple(C.landmarks()['hoodie'][f'grommet_{side}'])] + list(CORD_PX[side])
        for (x0, y0), (x1, y1) in zip(cpx[:-1], cpx[1:]):
            for t in np.linspace(0, 1, 12):
                xx, yy = int(x0 + t * (x1 - x0)), int(y0 + t * (y1 - y0))
                cords[max(0, yy - 4):yy + 5, max(0, xx - 12):xx + 13] = True
    cols = {}
    for name, (x0, x1, y0, y1) in regions.items():
        m = np.zeros_like(M)
        m[y0:y1, x0:x1] = True
        m &= hm & A & ~cords & (alpha > 0.99)
        if m.sum() < 50:
            continue
        p = ph[m].mean(0) * 255
        r = rgb[m].mean(0) * 255
        cols[name] = {'photo': [round(float(v), 1) for v in p], 'render': [round(float(v), 1) for v in r],
                      'diff': [round(float(a - b), 1) for a, b in zip(r, p)], 'n': int(m.sum())}
    out['colour_regions_srgb255'] = cols
    cvals_p, cvals_r = [], []
    for side in ('R', 'L'):
        pts = np.asarray(CORD_PX[side], np.float64)
        for yy in range(1130, 1330, 2):
            xi = int(round(np.interp(yy, pts[:, 1], pts[:, 0])))
            if A[yy, xi - 2:xi + 3].all():
                cvals_p.append(ph[yy, xi - 2:xi + 3].mean(0))
                cvals_r.append(rgb[yy, xi - 2:xi + 3].mean(0))
    if cvals_p:
        out['cords_centre_strip'] = {'photo': [round(float(v), 1) for v in np.mean(cvals_p, 0) * 255],
                                     'render': [round(float(v), 1) for v in np.mean(cvals_r, 0) * 255]}
    # tee colour where the PHOTO is tee (dark, by luminance: masks/tee.png also covers hood lining on
    # Kyle's left) and the render shows something opaque
    lum_p = (0.2126 * ph[..., 0] + 0.7152 * ph[..., 1] + 0.0722 * ph[..., 2]) * 255
    lum_r = (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]) * 255
    roi = np.zeros_like(M)
    roi[985:1110, 450:700] = True
    tm2 = roi & (lum_p < 21) & (alpha > 0.99) & (lum_r < 21) & ~sk
    if tm2.sum() > 50:
        out['tee_region'] = {'photo': [round(float(v), 1) for v in (ph[tm2].mean(0) * 255)],
                             'render': [round(float(v), 1) for v in (rgb[tm2].mean(0) * 255)], 'n': int(tm2.sum())}
    # metal: positions, and the bright aglet span / brightness against the photo (lum > 110 = bright metal)
    L = C.landmarks()['hoodie']
    pos = {}
    for side in ('R', 'L'):
        g = np.array(metal_info[side]['grommet'])
        a0 = np.array(metal_info[side]['aglet_start'])
        a1 = np.array(metal_info[side]['aglet_end'])
        uvp, _ = C.project(np.vstack([g, a0, a1]))
        (x0, y0), (x1, y1) = AGLET_PX[side]
        yr = np.arange(int(y0) - 12, int(y1) + 12)
        xc = np.round(np.interp(yr, [y0, y1], [x0, x1])).astype(int)
        mr = np.array([lum_r[yy, x - 3:x + 4].max() for yy, x in zip(yr, xc)])
        mp = np.array([lum_p[yy, x - 3:x + 4].max() for yy, x in zip(yr, xc)])
        box = (slice(int(y0) - 2, int(y1) + 3), slice(int(min(x0, x1)) - 6, int(max(x0, x1)) + 7))
        gx, gy = L[f'grommet_{side}']
        gb = (slice(int(gy) - 9, int(gy) + 10), slice(int(gx) - 9, int(gx) + 10))
        span = lambda m: [int(yr[m > 110].min()), int(yr[m > 110].max())] if (m > 110).any() else None  # noqa: E731
        pos[side] = {'grommet_px': uvp[0].round(1).tolist(), 'grommet_landmark': L[f'grommet_{side}'],
                     'aglet_px': [uvp[1].round(1).tolist(), uvp[2].round(1).tolist()],
                     'aglet_photo_bright_px': AGLET_PX[side], 'aglet_len_mm': metal_info[side].get('aglet_len_mm'),
                     'aglet_bright_rows_render_photo': [span(mr), span(mp)],
                     'aglet_lum_max_p90_render_photo': [[round(float(lum_r[box].max()), 1), round(float(np.percentile(lum_r[box], 90)), 1)],
                                                        [round(float(lum_p[box].max()), 1), round(float(np.percentile(lum_p[box], 90)), 1)]],
                     'eyelet_lum_max_p90_render_photo': [[round(float(lum_r[gb].max()), 1), round(float(np.percentile(lum_r[gb], 90)), 1)],
                                                         [round(float(lum_p[gb].max()), 1), round(float(np.percentile(lum_p[gb], 90)), 1)]]}
    out['metal'] = pos
    # top edge of the hood beside the head: first garment row per column (render) vs the photo's
    # hoodie mask (the photo's top edge is where the hair stops covering it)
    tops = {}
    for name, (x0, x1) in (('R', (335, 400)), ('L', (720, 790))):
        rr, pp = [], []
        for x in range(x0, x1, 5):
            a = np.nonzero(A[850:1050, x])[0]
            b = np.nonzero(hm[850:1050, x])[0]
            if len(a) and len(b):
                rr.append(850 + a[0])
                pp.append(850 + b[0])
        if rr:
            tops[name] = {'render_top_row_mean': round(float(np.mean(rr)), 1), 'photo_top_row_mean': round(float(np.mean(pp)), 1)}
    out['hood_top_rows'] = tops
    (out_dir / 'metrics.json').write_text(json.dumps(out, indent=1))
    # composite + outline overlay
    comp = ph * (1 - alpha[..., None]) + rgb * alpha[..., None]
    C.save_png(out_dir / 'front_over_photo.png', comp)
    edge = A & ~(np.roll(A, 1, 0) & np.roll(A, -1, 0) & np.roll(A, 1, 1) & np.roll(A, -1, 1))
    medge = M & ~(np.roll(M, 1, 0) & np.roll(M, -1, 0) & np.roll(M, 1, 1) & np.roll(M, -1, 1))
    ov = ph.copy()
    ov[medge] = (0.1, 1.0, 0.3)
    ov[edge] = (1.0, 0.2, 0.2)
    C.save_png(out_dir / 'outline_vs_photo.png', ov)
    side = np.concatenate([ph, comp], axis=1)
    C.save_png(out_dir / 'photo_vs_render.png', side)
    return out


def main(argv):
    import argparse
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument('--samples', type=int, default=64)
    ap.add_argument('--quick', action='store_true', help='workbench silhouette only')
    ap.add_argument('--no-views', action='store_true')
    ap.add_argument('--scale', type=int, default=100)
    ap.add_argument('--no-head', action='store_true', help='use ellipsoid proxies instead of head.py')
    args = ap.parse_args(argv)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    C.reset_scene()
    head_objs = {}
    if not args.no_head:
        try:                       # the real head as occluder / neck (build_character builds it first too)
            import head as HD
            if (C.TEX_DIR / 'lash_basecolor.png').exists():
                HD.lash_texture = lambda *a, **k: None     # don't rewrite head.py's texture from here
            res = HD.build(C.collection('KM preview head'))
            head_objs = {k: v for k, v in res.items() if hasattr(v, 'type')}
        except Exception as e:     # head.py is developed in parallel: fall back to proxies
            C.degraded(PREFIX, 'head.py not usable for the previews: ellipsoid proxies instead', e)
    objs = build(expect_head=bool(head_objs))
    info = build.last
    tris = {}
    for name, ob in objs.items():
        me = ob.data
        me.calc_loop_triangles()
        tris[name] = len(me.loop_triangles)
    print('[hoodie] triangles', tris, 'total', sum(tris.values()))
    textured = False
    if head_objs:
        if C.OBJ_LASHES in head_objs:
            head_objs[C.OBJ_LASHES].hide_render = True
        if C.tex_path('head_basecolor.png').exists() and C.OBJ_HEAD in head_objs:
            # the integrator's baked skin texture (subject units), as build_character assigns it
            skin = C.pbr_material('KM preview skin textured', base_color_tex='head_basecolor.png', roughness=0.52,
                                  specular_level=0.42, subsurface=0.12, subsurface_radius=(1.0, 0.35, 0.2),
                                  subsurface_scale=0.004, uv_map='UVMap')
            textured = True
        else:
            skin = C.pbr_material('KM preview skin', base_color=tuple(C.srgb_to_linear(np.array([0.78, 0.52, 0.42]))
                                                                      * np.array(C.ENV_E_FRONT)), roughness=0.55)
        for o in head_objs.values():
            if o.type == 'MESH':
                o.data.materials.clear()
                o.data.materials.append(skin)
        proxies = [o for o in head_objs.values() if o.type == 'MESH' and not o.hide_render]
    else:
        proxies = _preview_proxies(info['frame'])
        _subject_preview_materials({o.name: o for o in proxies})
    scene = bpy.context.scene
    cam = C.photo_camera()
    scene.camera = cam
    # previews render the way the character ships: the SUBJECT light, with the environment-calibrated
    # albedos converted exactly like build_character does (here through a Mix node, no files written);
    # the metal is already in subject units
    _subject_preview_materials(objs)
    C.setup_subject_world()
    if args.quick:
        scene.render.engine = 'BLENDER_WORKBENCH'
        scene.display.shading.light = 'STUDIO'
        scene.display.shading.color_type = 'MATERIAL'
        scene.render.film_transparent = True
        scene.render.image_settings.file_format = 'PNG'
        scene.render.image_settings.color_mode = 'RGBA'
    else:
        C.cycles_settings(args.samples)
    for p in proxies:
        p.is_holdout = True
    ground = bpy.data.objects.get('KM preview ground')
    if args.quick and ground is not None:
        ground.hide_render = True
    front = OUT_DIR / 'front_rgba.png'
    C.render_to(front, cam, (C.IMG_W, C.IMG_H))
    met = _metrics(front, OUT_DIR, info['metal_info'])
    # silhouette residuals of the built shape BEFORE the in-build lateral snap (warp)
    w = info['warp']
    tR, tL = outline_targets(info['frame'].L)
    rows = np.arange(905, 1448)
    umin, umax = w.before
    eR = umin[rows] - tR[rows]
    eL = umax[rows] - tL[rows]
    met['prewarp_extent_err_px'] = {'R_mean_abs': round(float(np.nanmean(np.abs(eR))), 2),
                                    'R_max_abs': round(float(np.nanmax(np.abs(eR))), 1),
                                    'L_mean_abs': round(float(np.nanmean(np.abs(eL))), 2),
                                    'L_max_abs': round(float(np.nanmax(np.abs(eL))), 1),
                                    'warp_max_px': round(float(max(np.abs(w.dR[905:1448]).max(), np.abs(w.dL[905:1448]).max())), 1)}
    met['triangles'] = tris
    met['triangles_total'] = int(sum(tris.values()))
    met['lighting'] = 'subject light (setup_subject_world); env-calibrated albedos x ENV_E_FRONT in memory'
    # the neckline with the head VISIBLE (a holdout would show the photo's own neck and tee there)
    if head_objs and not args.quick:
        for p in proxies:
            p.is_holdout = False
        hv = OUT_DIR / 'front_head_rgba.png'
        C.render_to(hv, cam, (C.IMG_W, C.IMG_H))
        Rh = _read_rgba(hv)
        ph = C.photo()
        comp = ph * (1 - Rh[..., 3:4]) + Rh[..., :3] * Rh[..., 3:4]
        C.save_png(OUT_DIR / 'front_head_over_photo.png', comp)
        y0, y1, x0, x1 = 860, 1160, 300, 820
        C.save_png(OUT_DIR / 'neck_hood_photo_vs_render.png',
                   np.clip(np.concatenate([ph[y0:y1, x0:x1], comp[y0:y1, x0:x1]], axis=1) * 2.2, 0, 1))
        met['head_visible_render'] = {'skin': 'textures/head_basecolor.png' if textured else 'flat proxy colour'}
        lp = C.gaussian_blur((0.2126 * ph[..., 0] + 0.7152 * ph[..., 1] + 0.0722 * ph[..., 2]) * 255, 1.0)
        lr = C.gaussian_blur((0.2126 * comp[..., 0] + 0.7152 * comp[..., 1] + 0.0722 * comp[..., 2]) * 255, 1.0)
        edge = {}
        for x in range(470, 691, 20):
            kp = np.nonzero(lp[960:1120, x] < 45)[0]
            kr = np.nonzero(lr[960:1120, x] < 45)[0]
            edge[x] = [int(960 + kp[0]) if len(kp) else None, int(960 + kr[0]) if len(kr) else None]
        met['neckline_skin_edge_rows_photo_render'] = edge
        win = {'hood_lining_L_650-690x1030-1050': (650, 690, 1030, 1050), 'tee_R_470-520x1010-1040': (470, 520, 1010, 1040),
               'cavity_L_700-745x905-940': (700, 745, 905, 940), 'cavity_R_350-380x915-950': (350, 380, 915, 950)}
        met['windows_head_visible_srgb255'] = {k: {'photo': np.round(ph[a:b, u:v].reshape(-1, 3).mean(0) * 255, 1).tolist(),
                                                   'render': np.round(comp[a:b, u:v].reshape(-1, 3).mean(0) * 255, 1).tolist()}
                                               for k, (u, v, a, b) in win.items()}
    (OUT_DIR / 'metrics.json').write_text(json.dumps(met, indent=1))
    print(json.dumps(met, indent=1))
    if not args.no_views:
        for p in proxies:
            p.is_holdout = False
        if ground is not None:
            ground.hide_render = False
        scene.render.film_transparent = False
        tgt = np.array([0.0, 0.0, 1.40])
        dist = 1.45
        for name, ang in (('view_front', 0), ('view_34_left', 35), ('view_34_right', -35),
                          ('view_profile', 90), ('view_back', 180)):
            a = math.radians(ang)
            loc = tgt + np.array([dist * math.sin(a), -dist * math.cos(a), 0.12])
            camv = C.look_camera('KM view cam', loc, tgt + np.array([0, 0, 0.02]), lens=50.0)
            C.render_to(OUT_DIR / f'{name}.png', camv, (720, 900))
    print('[hoodie] previews in', OUT_DIR)


if __name__ == '__main__':
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    main(argv)
