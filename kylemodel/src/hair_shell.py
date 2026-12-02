"""KM_HairShell: the opaque hair volume that carries the photo's hair at the photo framing.

The strand cards (hair.py) give the hair its 3D breakup, but alone they leave the photo's hair
partly uncovered in three.js (alpha-tested strips: see-through curtains, an open part, bare upper
ears) and cannot carry the photo's own clumps and sheen. This module adds one surface under them:

* geometry: a radial surface around the head's star centre, grown from the cards' outer envelope
  (inset INSET), kept outside the head, ears and the cards' cap, and HOOD_GAP clear of the hood (a
  deep breath moves it toward the hair). Where it exists is a smooth field over the directions, cut
  along its zero level (no stair-steps along any edge): the cards' coverage, the scalp above
  hair.py's hairline (crown), the photo's hair where the cards miss it and wherever the camera sees
  the place over the cards' cap where the photo shows hair add shell; wherever the photo camera sees
  it in front of skin it is cut MARGIN_PX past the photo's hair (and wisp) edge, so the photo draws
  that edge (fringe tips, ear tops, temples). The photo only adds shell where the skin under it
  faces the camera (near a silhouette it cannot tell how far behind the hair hangs), except over the
  ear tops near the ear (the colour classifier decides there). Sideburns in front of KM_Head's own
  ears are added where the photo allows. The clearance over the ears is rounded (no ledge), the
  radius is smoothed harder below the ear lobes (no creased sheets), and the outline from the photo
  camera is fitted to the photo's hair mask (the traced outline included, except over the light
  house beside Kyle's left ear). In the part zone the shell's vertices then slide back along the photo
  camera's rays onto the forehead (edge_onto_skin): the part is a groove at the skin, not a pale strip a
  few mm off the head, and every vertex projects where it did; at the eyes' outer corners the edge lies on the
  temple skin (corner_radius) and the colour mask's islands there (the lashes converging on the canthus) are no
  hair (corner_islands);
* patches with their own UV islands (photo projection, atlas corners): KM_HairCap's faces the photo
  camera sees in the gap between a curtain and the jaw move into the shell (they get the photo's
  hair; KM_HairCap loses them), and the hair falls over the ear tops (KM_Head's upper ear, CLEAR_EAR
  out, decimated), down to the photo's hair edge;
* texture: the photo projected onto the side the camera sees (z-buffered against the head, hood and
  the shell itself; the inner side of the back hair seen beside the neck too), delit with the
  subject light like the skin (face_texture.py), with a soft alpha matte from the photo. The sharp
  photo where the camera saw the surface face-on (further toward grazing at the crown), its blurred
  colour at grazing angles; where the photo's hair is mixed with what is behind it (the outer band
  along the side outline, thin strands over the trees and the house: photo_trust) the dense side
  hair is synthesized instead (its colour and contrast per side, strands along the outline, opaque).
  Where the hair meets the skin (fringe tips, part, temples, cheeks, ear tops) the shell carries the
  photo itself, opaque down to the matte's EDGE_CUT: the photo's own soft hair-to-skin ramp shows.
  Unseen parts (and the parts the camera only grazed: g_free) get hair colour that renders like the
  photo's hair under the subject light, in locks of strands (lock_field: lock-scale brightness with
  darker gaps, wavy strands, band-limited toward the crown, a calm twisting whorl, the crown's colour the
  photo hair's median), with pointed, soft-edged locks of different lengths along the lower edge
  (lock_ends; short where the hair hangs beside the neck; never where the photo camera sees the shell).
  Written with straight alpha (common.save_png);
* cards: card stations under the shell are dropped, the one where a card emerges is narrowed to a
  point on the shell (no card pierces it, none hides under it); cards near the crown whorl and
  stubs go; the cards the photo camera sees over the photo's hair interior, over skin, past the
  outline or floating above the crown go too, and so do the flyaways (the shell shows the photo's own
  hair there), and those on the top of the head (they lay flat on it as black strips): the cards along
  the outline, the sides and the back stay;
* skinning: one smooth neck-share field over the shell (KM_Head's share under it, smoothed over the mesh,
  rising to 1 near the hood); the cards, the cap and the moved cap faces copy it from their closest
  shell point, so nothing slides against the shell when the head turns (shell_neck_share,
  adopt_shell_share). KM_HairCap is single-sided (hair.py): from below its flat back faces showed.
* round 3 (after the round-2 merge widened the neck and refitted the hood): enclosed pinholes in the existence
  field are filled where only the background lay behind them (fill_pinholes: a back-of-head direction trimmed through
  the gap beside the right ear lobe let the cap and the background show through lock-shaped slits from behind); the
  shell's faces keep PATCH_HOOD_GAP from the hood face-to-point both ways (off_hood: the hood's rim behind the neck
  reached the middle of long lower-edge faces, 1.55 mm at rest, 0.33 mm at a sigh); KM_HairCap faces through the
  shell go (cap_faces_crossing: shards beside the shell's edge at the head-turn extremes).

Built inside the assembled scene by build_character.py, after hair.py has been built and posed
(world == character frame). The albedo is already under the subject light: CALIBRATED_UNDER='subject'.
build.stats / build.debug hold the last build's numbers and per-direction fields (dev tools).
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import face_texture as FT  # noqa: E402
import hair as HR  # noqa: E402  (public names used: WEDGE, ctx, posed, unposed, azel, hairline_el, head_neck_weights)
import head as HD  # noqa: E402

CALIBRATED_UNDER = 'subject'
OBJ_SHELL = C.OBJ_HAIR_SHELL
MAT_SHELL = C.MAT_HAIR_SHELL
TEX = 2048
OUT_NAME = 'hair_shell_basecolor.png'

ICO_SUBDIV = 6                 # 10242 directions, ~2.2 deg apart (~3.5 mm on the scalp); the edge is cut smoothly
STAR_CANON = (0.0, -18.0, -82.0)   # head.py's star centre (canonical mm)
ENV_RADIUS_DEG = 3.0           # card vertices within this angle feed a direction's envelope
ENV_PERCENTILE = 85.0          # of their radii (flyaways do not inflate the envelope)
INSET = 0.002                  # m inside the cards' outer envelope
CLEAR_HEAD = 0.0018            # m outside the skin, ears and eyes (not the lashes)
CORNER_PX = 14.0               # photo px from an eye's outer canthus: hair-mask components reaching this close and no
CORNER_ISLAND_PX = 150         # larger than this (px) are the lashes converging on the canthus, not hair; no wisps
#                                grow within CORNER_PX of it (corner_islands)
CORNER_ZONE_MM = (12.0, 28.0)  # mm from an eye's outer canthus (the skin under the shell; heights above it x CORNER_UP)
CORNER_UP = 1.5                # and photo px inside the photo's hair (CORNER_EDGE_PX): the shell's edge lies CORNER_CLEAR
CORNER_CLEAR = 0.0025          # off the skin within the first values, at its own radius beyond the second ones
CORNER_EDGE_PX = (4.0, 16.0)   # (corner_radius)
CLEAR_HOOD = 0.004             # m inside the hood / tee (along the radial direction)
HOOD_GAP = 0.0065              # m: least distance of any shell vertex to the hood / tee (a deep breath)
EXT_THICK = 0.0035             # m: shell over skin where the photo / scalp asks for hair the cards miss
EDGE_SKIN_PX = (1.0, 10.0)     # photo px from the photo's skin: the shell's edge slides onto the skin below, not above
EDGE_SKIN_REACH = 0.030        # m: ... where the skin lies at most this far behind it along the photo camera's ray
EDGE_SKIN_CLEAR = 0.0015       # m: clearance kept from the skin there (along the skin's normal)
EDGE_SKIN_PART_PX = 6          # px around the part zone where it applies (see edge_onto_skin)
MARGIN_PX = 4.0                # px the shell reaches past the photo's hair edge where it borders skin
SKIN_ZONE_PX = 10              # px: within this of the photo's skin, the photo decides the shell's extent
PART_PX = 14                   # px: half-width of the part zone (luminance matte) around hair.WEDGE
SIL_ERODE = 1                  # px: the outline is fitted to the hair mask eroded by this much
FIT_DARK = 0.03                # linear lum: the traced outline's hair counts for the fit only over a darker background
FIT_ITERS = 8
MAX_FIT_PX = 70                # outline targets further than this are not the same outline
FIT_STEP = 0.005               # m: largest radial correction per fit iteration
E_FLOOR = 0.55                 # delighting never divides by less (side/down-facing hair is not lambertian)
ALB_MAX = (0.075, 0.055, 0.060)  # linear: brightest plausible hair albedo (the photo's sheen included)
SHARP_LO, SHARP_HI = 0.30, 0.55  # |cos| between normal and photo ray: sharp photo above (no stretch off-axis)
BLUR_LO, BLUR_HI = 0.04, 0.16    # ... the photo's blurred colour above this (grazing views of it)
SHARP_CROWN = (0.14, 0.30)     # ... at the crown (photo rows above CROWN_ROWS)
CROWN_ROWS = (520.0, 580.0)
PHOTO_BLUR_PX = 5.0            # sigma of that blurred colour (photo px)
UNSEEN_GAMMA = 0.30            # unseen hair renders as the photo's hair x (irradiance luminance)^gamma
ALPHA_LO, ALPHA_HI = 0.45, 0.65     # photo alpha ramp away from skin: grazing parts keep alpha 1 (outline)
END_LEN = 0.052                # m: the locks' pointed ends along the unseen lower boundary reach this high (r8: was 0.036)
# lock layers along it: (pitch m, width range m, (point end above the boundary: lo, hi, skew power), point length)
# r8: longer spread of the tips (a few locks reach the boundary, others end up to ~3.4 cm above it) and wider width range
END_LAYERS = ((0.0075, (0.0060, 0.0170), (0.0, 0.032, 1.25), (0.016, 0.030)),    # outer locks
              (0.0040, (0.0012, 0.0024), (0.002, 0.034, 0.8), (0.006, 0.014)),   # wisps between them
              (0.0100, (0.0090, 0.0160), (0.016, 0.028, 1.0), (0.005, 0.012)))   # the layer under them (shorter)
NAPE_HEM_PLANE = (-0.040, -0.075)  # m behind the head's middle plane (toward the photo camera is +): the nape locks reach their full length
LOCK_TIP_POW = 0.55            # r8: the locks' tips (was 0.75): blunter, clump-like, less of a saw
END_FRAY = 0.35                # the locks' points fray: their width varies this much along the last part
END_FREE = 0.35                # ... and only this long where the hair hangs beside the neck (below CURTAIN_Z: from
CURTAIN_Z = (1.620, 1.600)     # the front quarters the background showed between long locks there); m
END_SOFT = 0.00035             # m: alpha ramp across a lock's edge (the alpha test cuts smooth sub-texel contours)
LOCK_RHO = 0.090               # m from the crown axis where the locks' widths below hold (they narrow toward the crown)
LOCK_OCTAVES = ((0.009, 0.040, 1.0), (0.005, 0.026, 0.5))   # lock-scale colour: (width, length m, amplitude)
LOCK_FINE = ((0.0011, 0.030, 1.0), (0.0006, 0.018, 0.6), (0.0021, 0.045, 0.5))   # strands inside the locks
LOCK_FINE_MIN = 0.0005         # m: finer strand cells fade out (toward the crown they would alias into a starburst)
LOCK_TWIST = 0.9               # rad: the strands spiral out of the whorl (no radial starburst)
LOCK_CONTRAST = (1.9, 2.3)     # log-albedo gain of the lock / strand terms (x the photo hair's own log spread; r8: was 1.5, 1.6)
LOCK_MEAN_FIX = 0.86           # r8: the stronger lock term lifts the lognormal mean: back to the photo hair's level
LOCK_HUE = 0.18                # r8: warm (R) / cool (B) shift across the locks, +-this x the lock term
SHEEN_EL = 28.0                # r8: elevation (deg above the star centre) of the sheen band on the unseen hair
SHEEN_W = 16.0                 # ... its width (sigma, deg)
SHEEN_AMP = 0.28               # ... and its gain (x the locks' own variation)
UNSEEN_FACING = (0.05, 0.12)   # |cos| toward the photo camera below which a seen texel counts as unseen (grazing):
#                                at the sides (the curtains' folds keep the photo's colour), at the crown rim
PUSH_FACING = 0.35             # the unseen hair's colour spreads from texels the photo camera saw at least this face-on
VIS_LOOSE = 0.0015             # m: depth tolerance of 'perhaps seen by the photo camera' (no off-axis strand ends there)
CROWN_MEDIAN = (0.040, 0.090)  # m from the crown: the unseen hair's colour is the photo hair's median inside, spread beyond
SIDEBURN_W = 0.022             # m: sideburn width in front of the ear (KM_Head's own pinna)
SIDEBURN_LOW = 0.45            # its lower end, as a fraction of the ear's height from the lobe ...
SIDEBURN_SLANT = 0.6           # ... rising toward the face by this much per metre in front of the ear
CROWN_CALM = (0.020, 0.060)    # m from the crown: strand contrast fades in (no whorl starburst)
DROP_FRONT_CARDS = True        # cards over the camera-facing hair go (the shell shows the photo there)
SPECULAR = 0.012               # the photo's sheen is in the albedo: almost no extra sky reflection
ROUGHNESS = 0.62
LUM = np.array([0.2126, 0.7152, 0.0722])
# where the photo's hair is mixed with the background (photo_trust): the dense side hair is synthesized
BAND_PX = (22.0, 40.0)         # px inside the person outline: always synthesized below, the photo beyond
BAND_ROWS = (545.0, 585.0)     # photo rows where that starts (the top's rim against the sky keeps the photo)
EXPOSED_PX = 35.0              # px inside the outline where the photo's colour must also look clean
LOBE_ROWS = (790.0, 815.0)     # ... and below the ear lobes (thin curtains over the trees and the house)
TRUST_MIX = (0.70, 0.92)       # matting share of clean hair (vs the local background) that is trusted
DENSE_ROWS = (580.0, 790.0)    # photo rows of the dense side hair whose statistics the band copies
MID_X = 580.0                  # photo x between the eyes: Kyle's right side hair left of it, his left right of it
BAND_CAP_PCT = 90.0            # the synthesized band is never lighter than this percentile of it (no light rim)
BAND_GAIN = 1.25               # x the dense side hair's texel median (texel-weighted, it sits below its pixel median)
# the band's strands in photo px (they fall straight down at the sides): (across, along, amplitude)
BAND_STRANDS = ((2.4, 48.0, 1.0), (5.5, 90.0, 0.6), (1.3, 30.0, 0.4))
# where the hair meets the skin: the photo itself, opaque down to the matte's EDGE_CUT (+-EDGE_SOFT)
EDGE_CUT, EDGE_SOFT = 0.15, 0.08
EDGE_BLUR_PX = 1.0             # the matte is blurred this much along the skin (no 1-px stair-steps)
WISP_PX, WISP_MATTE = 14, 0.35  # wisps grown from the hair over the skin (px, least matte)
EAR_ZONE_PX, EAR_ZONE_ROWS = 12, 26     # ear tops: px around the visible ear, rows below its top
JAW_ZONE_PX, JAW_ZONE_ROWS = 14.0, (790.0, 905.0)   # the lock over Kyle's left jaw edge (face_outline.L)
# Off: the shell over the jaw edge is hair lying on the jaw's side (the photo camera grazes it): from the
# side it shows as a flat dark patch on the cheek (+30..+90 deg), worse than the exposed jaw edge
JAW_LOCK = False
EAR_ZONE_SHELL = True          # the shell at the ears reaches down to the photo's hair edge too ...
EAR_ZONE_MM = 0.048            # ... where it lies within this of the ear (m). 32 mm suited the old slab ears: the closed ear
                               # shells are 3 mm narrower and the shell around them is shaped by their rolled rims, so the
                               # sheet in front of Kyle's left ear top (the lock the photo shows there) lies 29-48 mm from the
                               # pinna's vertices (23-37 mm before) and was cut: the camera saw the curtain's inner side, a
                               # jagged dark cluster at the top of the ear at the photo framing (the zone stays confined to
                               # the photo's ear tops, EAR_ZONE_PX / EAR_ZONE_ROWS)
SMOOTH_LOW = (1.612, 1.590, 1.550, 1.575)   # m (z): at the ear lobes the shell's radius is smoothed harder
#                                (fading in below 1.612, out again below 1.575: the curtains' lower edge stays) ...
SMOOTH_LOW_ITERS = 10          # ... this many extra Laplacian passes (down to the hood they moved the curtains' lower
#                                edge: see-through notches from +30 deg)
PINHOLE_DIRS = 3               # enclosed holes in the existence this small (directions) are filled (fill_pinholes)
# The hem around the ears. Off-axis (close-ups at +-30..130 deg) the shell's lower edge over and around the ears showed
# comb teeth, horizontal streaks, floating specks and see-through gaps. Their sources: the unseen hair's lock_ends (gaps
# up to END_LEN = 36 mm deep, tuned for the curtains' free ends: a comb where the hem lies on the head over the ears), and
# the alpha's regimes (the photo's matte, its tuned strand ends, the lock ends) switched per texel by a depth test that
# flickers where the photo camera grazes the shell (rows of texels alternating: streaks). Within EAR_HEM_R of the pinna
# the alpha is the photo's (as tuned) where the photo camera sees the shell face-on enough (EAR_HEM_FACING; a slope-scaled
# depth test, smoothed over the atlas: no per-texel switching), else a shallow hem of tapered locks (hem_locks: lock-scale
# tips, a layer under them closes the gaps a few mm up), which on texels the photo camera sees never reaches past the
# photo's hair edge (its smooth signed distance, not the matte: nothing stretched along the side)
EAR_HEM = True
EAR_HEM_R = (0.045, 0.065)     # m from the pinna: the ear hem in full, fading out by the second ...
EAR_HEM_BELOW = (0.015, 0.003)  # ... and below the ear lobe by these (m under its lowest point): the curtains' ends by
#                                the neck keep their tuned locks (the photo framing's outline there)
EAR_HEM_FACING = (0.04, 0.14)  # |cos| toward the photo camera: the synthesized hem below the first, the photo's alpha above
EAR_HEM_COLOUR = (0.15, 0.45)  # ... and the synthesized hair's colour below the first, the photo's above (the photo's
#                                colour stretched over the side showed as light streaks behind the ears)
EAR_HEM_SLOPE_PX = 1.0         # 'seen by the photo camera': depth tolerance + this many photo px of the texel's footprint
EAR_HEM_BLUR = 1.5             # texels: the regime weights are smoothed over the atlas
EAR_HEM_SDF = 1.0              # photo px: soft edge of the photo's hair region that clips the hem on seen texels
HEM_LEN = 0.022                # m above the lower boundary: opaque from here up (round 6: 0.012, a straight hem)
HEM_TIP = 0.3                  # a hem lock's tip keeps this share of its width (rounded, not a hairline point)
HEM_EDGE_R = 0.004             # m: the hem's lower boundary = boundary vertices whose outward direction, averaged over
HEM_EDGE_DOWN = -0.5           # this radius along the boundary, points down at least this much (a jagged vertical edge,
#                                such as the curtain's front edge behind the ear, has no tips: it showed dotted holes)
# hem lock layers: (pitch m, width range m (wider than the pitch: they overlap), tip range m above the boundary,
# taper length range m)
# (round 6, "fix the straight hair edge at the top of the ear": from the side the hem over the ears read as a straight,
# helmet-like cut; its locks now end at different heights, 0-9 mm up, and overlap less: pointed lock ends, a layer under
# them closing the notches from 4-11 mm up; round 5's: pitch 6.5 / widths 7.5-11.5 / tips 0-4 / tapers 6-10 mm and
# 4.5 / 5.5-8.5 / 3-6 / 3-5 mm, opaque from 12 mm)
HEM_LAYERS = ((0.0065, (0.0060, 0.0095), (0.0, 0.009), (0.008, 0.015)),     # outer locks
              (0.0045, (0.0050, 0.0080), (0.004, 0.011), (0.004, 0.008)))    # the layer under them
# Within the ear hem's zone, at photo px next to skin whose matte is below EAR_SEE_THROUGH, the shell's front layer
# follows the matte (transparent): the photo camera sees the layers behind it too. The z-buffer took every shell layer as
# opaque, so those were 'unseen' and took the synthesized hem's alpha and dark colour (a dark wedge on Kyle's left ear top
# at the photo framing, behind the transparent inner side of a fold of the shell there). Now they follow the photo as well.
EAR_SEE_THROUGH = 0.5
# The ear patch's texels the face hides from the photo camera (the ear's front edge behind the cheek; KM_Head without its
# ears) carry no hair: nothing in the photo says there is any, and off-axis they stood as a black sliver between the ear
# and the cheek (er-y0 / el-y0). Texels the ear itself hides (the helix rim's back) keep the hem.
EAR_PATCH_FACE_HIDDEN = True
# Small opaque islands of the shell's alpha (texel components at the alpha cut) that reach into the ear hem's zone, at most
# EAR_ISLANDS[0] texels: cleared when the photo camera does not see them, or sees them as at most EAR_ISLANDS[1] photo px.
# Up close they were floating specks and dark dashes below the hem (the matte's wisps and the lock tips cut off on grazing
# texels: er-m30 / er-m60 in front of Kyle's right ear); at the photo framing they are a few px of grazed wisps.
EAR_ISLANDS = (400, 15)
# The ear patch hugs the ear's relief 1.5 mm out, its faces turned down and back: from the side its hair rendered ~10 levels
# darker than the shell's hair around it (luma ~18 vs ~28 at 90 deg: a near-black block on the ear top). Its texels the
# photo camera does not see (behind the main shell's opaque alpha, or turned away) take this gain on their colour (linear;
# hair texels only, at most ALB_MAX); the ones it sees keep the photo's.
EAR_PATCH_UNSEEN_GAIN = 1.7
PATCH_SEEN_SS = 4              # supersampling of the photo px for that test (the main shell's alpha cut per sub-px)
PATCH_SEEN_R = 2               # sub-px: seen when the main shell leaves any sub-px within this of the texel's open


# Round 5 (the user: "fix the hair on the left side": the photo framing's left, Kyle's right). Behind and below Kyle's
# right ear the photo camera sees the shell's inner side (the back hair beside the neck, between the curtain's hem over
# the ear and the hood) and KM_HairCap's faces moved into the shell (cap_patch). The shell there lies between the neck
# and the hood and follows the hood's folds: crumpled facets whose normals swing by up to ~90 deg, lit by the sky ~2x
# brighter than the curtain above as grey streaks and blotches (a smeared, plastic-looking mass at the photo framing);
# the cap's faces showed as thin diagonal shards seen edge-on; and the band synthesized along the outline (photo_trust)
# took the dense side hair's albedo there, so every fold showed. In that zone (right_nape_weight): the shell's normals
# are smoothed over its mesh and, on the inner side the photo camera sees, turned to face that camera (shading only, the
# surface stays where it is; the bake and the exported custom normals agree), the cap's faces are dropped instead of
# moved into the shell, and the inner side takes the photo's own hair colour (pushed out from the clean hair pixels: no
# trees) delit with that light, as the rest of what the photo camera sees does. Elsewhere the hair renders as before
# (photo-framing captures differ by < 1 level outside the zone; the cap patch's atlas re-packs).
RIGHT_NAPE = True
RIGHT_NAPE_X = (452.0, 472.0)     # photo px: the zone lies left of these columns (fading out between them) ...
RIGHT_NAPE_ROWS = (742.0, 762.0)  # ... and below these rows (fading in): the right ear's top, where the curtain's front
                                  # layer ends
RIGHT_NAPE_SIDE = (0.012, 0.028)  # m to Kyle's right of the star centre (fading in): his right side only
RIGHT_NAPE_SMOOTH = 40            # Laplacian passes of the normals over the shell's mesh (~2-3 cm)
RIGHT_NAPE_FACING = (0.20, 0.40)  # |cos| toward the photo camera from which the inner side takes the photo's colour
# Round 11 (2026-12-02, the user: "check something similar that is choppy to make it natural"): the same zone behind and
# below Kyle's LEFT ear (the photo framing's right). The photo camera sees the shell's inner side there too (photo px
# ~684-758 x 757-920, between the jaw, the ear's back rim and the hood), and it rendered as a grey-mauve slab with
# streaks (median 0.09 linear where the photo's hair is ~0.03) and darker blocks along the hood (0.097 where the photo
# shows 0.035). LEFT_NAPE mirrors RIGHT_NAPE there (nape_weight: smoothed normals, the inner side's lighting normal
# toward the photo camera, the cap's faces dropped; the INNER_LIGHT zone leaves it to these, as on the right) but keeps
# the band's colour on the inner side (LEFT_NAPE_PHOTO_COLOUR off: the photo's colour pushed out from the few clean
# hair pixels between the strands and the bright houses behind them gave a flat mauve slab, median 0.085). Result at
# the photo framing: dark hair with the band's strands, no grey streaks; along the hood 0.070 (was 0.090, photo 0.031)
LEFT_NAPE = True
LEFT_NAPE_X = (670.0, 690.0)      # photo px: the zone lies right of these columns (fading in): the left ear's attach
                                  # (ear_L.attach_top x 717) mirrored from the right's (436 -> 452-472)
LEFT_NAPE_ROWS = (750.0, 770.0)   # ... and below these rows (fading in): the left ear's top (ear_L.attach_top y 750)
LEFT_NAPE_SIDE = (0.012, 0.028)   # m to Kyle's left of the star centre (fading in): his left side only
LEFT_NAPE_PHOTO_COLOUR = False    # True: the photo's own hair colour on the inner side, as RIGHT_NAPE (see above)
# Round 6 (the user: "fix the straight hair edge at the top of the ear"). At the photo framing the curtain's front layer
# over Kyle's right ear ended in a ruler-straight horizontal cut at the ear's top (photo row ~755, from the hair's outline
# to the ear's rim) with a 1-3 px bluish line under it: the photo shows the curtain hanging on behind the ear, but the
# radial shell cannot hold its forward-facing front there (a near-vertical wall between the ear's back rim and the
# curtain flared ~25 mm out behind it), so the photo camera looked through the gap at a fold of the shell over the ear
# top (its inner side lit by the sky: the bluish line) and at the inside of the back hair ~13 cm further back. The
# shell's existence cannot be extended there (lateral to the ear it hung over the ear from the side: a dark flap at
# -30..-90 deg). EAR_BACK: a sheet facing the photo camera just behind the ear's rearmost point (a plane of constant
# depth, EAR_BACK_GAP behind it), over the photo's hair between the outline and the ear's outer rim and, below the lobe,
# over to the jaw and the neck, from under the front layer's cut down to the hood (EAR_BACK_ROWS); its top takes the
# band's colour as it renders above the cut (EAR_BACK_BAND, EAR_BACK_REF); a patch like the ear tops' (the photo's colour and matte where
# the photo camera sees it, its own UV island), riding on the head and neck like the head under it. From the front it
# is the photo's curtain at about its own depth, from the side it lies edge-on behind the ear.
EAR_BACK = True
EAR_BACK_ROWS = (738.0, 884.0)     # photo rows: from under the front layer (cut at ~752) to the hood (the hair ends there)
EAR_BACK_RIM_PX = 2.0              # px it reaches in under the ear's outer rim (the ear hides it there)
EAR_BACK_OUT_PX = 3                # px past the photo's hair (the matte cuts the outer edge)
EAR_BACK_GAP = 0.003               # m behind the ear's rearmost vertex
EAR_BACK_STEP = 3.0                # photo px between its grid vertices (~1.5 mm)
EAR_BACK_LOBE_PX = -4.0            # px below the ear's lowest rim point from which the photo's hair alone bounds it ...
EAR_BACK_UNDER_PX = 50.0           # ... out to this many px right of the rim (the jaw and the neck)
EAR_BACK_CLEAR = 0.003             # m: least distance of its vertices to the head
EAR_BACK_BAND = (754.0, 780.0)     # photo rows over which the sheet's colour goes from the curtain's band above (the
                                   # synthesized dense side hair the front layer ends in) to its own: no tone step
# the front layer's lower edge there curls back over the ear's top: the photo camera sees the inside of that ledge (back
# faces, 1-3 px under the cut, lit from behind: the bluish line). The back-facing texels the photo camera sees in this
# zone (EAR_LEDGE_X / EAR_LEDGE_ROWS, photo px) are cleared: the sheet behind shows (only a few mm of the ledge's outside
# from behind)
EAR_BACK_REF = (370.0, 400.0, 744.0, 754.0)   # photo px (x0, x1, y0, y1): the front layer's texels just above the cut
EAR_LEDGE_X = (366.0, 371.0, 406.0, 414.0)   # in from the outline (no background through), out to the ear's rim
EAR_LEDGE_ROWS = (748.0, 751.0, 762.0, 768.0)
# (review of round 6) the sheet's top, under the front layer, stayed inside the photo's hair mask, which reaches a few px
# past the shell's fitted outline there: a dark hook on the outline at the ear's top. Above EAR_BACK_TOP_ROW it keeps
# EAR_BACK_INSET_PX inside the main shell's outline (its vertices' leftmost photo column per row)
EAR_BACK_TOP_ROW = 762.0
EAR_BACK_INSET_PX = 2.0
# Round 9 (the user: "some parts are choppy like the hair when my model turns"): see side_slide
SIDE_SLIDE = True
SIDE_SLIDE_LEN = 0.022             # m along the mesh above the edge over which the hair tucks in (cosine falloff)
SIDE_SLIDE_MAX = 0.025             # m: the edge recedes at most this far along its photo ray
SIDE_SLIDE_SKIN_PX = 4.0           # photo px: edge vertices this close to the photo's skin (ears included) seed it ...
SIDE_SLIDE_X = (440.0, 725.0)      # ... left / right of these photo columns (the ears' tops and the curtains' ends by them;
#                                    with the temples' front edges too, 470 / 690, the hair beside the eyes showed light streaks)
SIDE_SLIDE_ROWS = (715.0, 790.0)   # ... between these photo rows (the hair's lower ends at the ear tops)
SIDE_SLIDE_SIDES = ('R',)     # Kyle's sides it applies to: 'R' = photo x < SIDE_SLIDE_X[0], 'L' = x > SIDE_SLIDE_X[1]
SIDE_SLIDE_CUT = 0.45              # r9 fix pass: the slid edge texels' alpha cuts the matte here, not at EDGE_CUT (their skin-
#                                    coloured ramp below it showed as a light rim from the side; at the photo framing KM_Head's
#                                    skin shows there instead)
SIDE_SLIDE_MATTE_BLUR = 1.0        # photo px: the slid texels' matte is blurred this much more (tilted toward the photo rays,
#                                    one photo px covers several screen px from the side: its stair steps showed)
SIDE_SLIDE_FAIR = (6, 2, 8)        # r9 fix pass: Laplacian passes of the edge distance, rings of min-erosion of the reach,
#                                    passes of the final displacement (the per-vertex slide differed between neighbours:
#                                    the tucked edge showed facet-sized stair steps and a barb from the side)
SIDE_SLIDE_REACH = 0.090           # m along the photo ray: the head (ears included) within this
# r9b (N1: the black block above Kyle's left ear with the head turned to his right): on his left the curtain's lowest lock
# beside the ear's top rim lies ~4.5 cm in front of the ear along the photo rays, which pass beside the ear and miss the
# head (side_slide left them in place). SIDE_SLIDE_L_MISS: on Kyle's left those rays slide to the ear's rim depth instead
# (the median optical-axis depth of the ear's outermost photo columns + SIDE_SLIDE_L_MISS_GAP), within SIDE_SLIDE_L_X.
# Tried in r9b and left OFF: with Kyle's left side on, the block at the ear top went (n) but the slid curtain between the
# temple and the ear showed as a long grey-black dagger along the hem in every left close-up (earl-p60 / p90 / p130: 20-29k
# px > 24) at falloff lengths 22 / 35 / 50 mm, also with SIDE_SLIDE_L_CLEAR; at p the thin lock tip became a dark wedge
SIDE_SLIDE_L_MISS = False
SIDE_SLIDE_L_MISS_GAP = 0.004      # m behind the ear rim's depth
SIDE_SLIDE_L_X = (725.0, 800.0)    # photo columns where it applies
SIDE_SLIDE_L_LEN = None            # m: the falloff length along the mesh on Kyle's left (None: SIDE_SLIDE_LEN)
SIDE_SLIDE_L_MAX = 0.060           # m: the left's slide at most
SIDE_SLIDE_L_CLEAR = False        # the slid texels on Kyle's left whose photo rays meet the ear-top patch are cleared (the patch carries the photo there)
SIDE_SLIDE_EAR_DEPTH = {}          # (set by build: {'L': depth} of the ear rims)
SIDE_SLIDE_CLEAR = 0.006           # m kept off it (the ear-top patch lies 1.5 mm out)
SIDE_SLIDE_SMOOTH = 16             # Laplacian passes of the reach over the zone
SIDE_SLIDE_MISS_RINGS = 6         # Laplacian passes of the 'ray missed the head' indicator: the slide fades out near misses
SIDE_SLIDE_EDGE_W = 0.35           # texels slid by more than this share carry the hair's colour, not the photo's skin ramp
#                                    (r9 fix pass: 0.5 left a 1-texel line of the photo's skin ramp at the lock's edge, a pale
#                                    seam against the dark inside of the curtain with the head turned to Kyle's right)
#                                    (0.15: a darker band above the ear top at the photo framing)
# r9: the hem the photo camera sees over and in front of the ears (the cut along the photo's hair edge at the ear tops) is
# the photo's matte, smooth along the edge: with the head turned it lies over the cheek as a ruler-straight cut (the
# radial surface holds it up to 6 cm in front of the ear top it is drawn against). Its last few mm take lock tips of
# different lengths (seen_tips): from the side, pointed lock ends; at the photo framing a few px of wispy edge
SEEN_TIPS = False                  # (tried: a ragged comb from the side; at the photo framing notches showed the dark
#                                    inside of the left curtain)
SEEN_TIP_LAYERS = ((0.0045, (0.0040, 0.0065), (0.0010, 0.0045), (0.0020, 0.0040)),    # (pitch, widths, tip heights, tapers) m
                   (0.0030, (0.0020, 0.0035), (0.0005, 0.0030), (0.0015, 0.0030)))
SEEN_TIP_LEN = 0.0085              # m above the hem's lower boundary: no tips from here up
# Round 9b (the user: "fix the shards"): a head turn of the idle animation shows the shell's INNER side (its back faces)
# through the gaps between the curtains and the cheeks, behind the ears and between the jaw and the hood. three.js lights
# a back face with the flipped normal and the image-based light has no occlusion: where the curtain flares out and down
# (behind Kyle's left ear) the inner side faced the sky (x2.5 the light of the outside) and rendered as a light grey-mauve
# slab next to the cheek; where the photo camera never saw it the synthesized colour was spread from the photo's shadowed
# hair behind the ear (an albedo half the hair's) and rendered as black shards. INNER_LIGHT: the vertices whose inner side
# a view of the idle envelope sees (the head turned by INNER_VIEWS about the atlas joint; the head, the shell's opaque
# faces and the hood hide them; faces the photo framing cuts away and the ear hem's lock tips hide nothing) form a zone
# (smoothed over the mesh) where the shading normals are smoothed and their vertical component goes toward +INNER_TILT
# where the curtain faced down and out (its outside now faces the sky a little and its inside the ground, as a curtain's
# shaded inside does) and toward 0 where the photo camera sees the inner side (else that photo colour, delit for the
# inside, would light the outside up from behind); the bake and the exported normals agree; the photo's weights and which
# side the photo camera sees keep the shell's own normals, so the photo framing renders as before (the colour spread into
# the unseen hair and the photo hair's statistics too). Where the envelope shows the inner side and the photo camera does
# not depend on the texel, its inside renders inside the hair's luminance band (INNER_BAND, the local mean; the strands
# kept; light flecks compressed) with the hair's hue and darker near the hood, while its outside renders as with the
# shell's own normals (at most INNER_DARK darker, INNER_LIMIT lighter): the same texels are the outside of the side and
# back hair the side views see (applied over the whole zone it darkened the left side hair from the side by ~5 levels)
INNER_LIGHT = True
INNER_VIEWS = ((17.5, 0.0), (-17.5, 0.0), (10.0, 0.0), (-10.0, 0.0), (15.0, 6.0), (-15.0, 6.0), (15.0, -6.0),
               (-15.0, -6.0), (0.0, 4.0))     # (yaw, pitch) deg: the harness poses p / n, the turns between, up / down
INNER_BACK = 0.15                  # cos: the camera lies at least this far on the vertex's inner side
INNER_Z = (1.690, 1.672)           # m: the zone fades out above these heights (the ear tops; the crown keeps its light)
INNER_HEM = 0.012                  # m above the ear hem's lower boundary: its faces hide nothing (lock tips)
INNER_BAND_SPREAD = (3, 2.0)       # (Laplacian passes, gain) of the band's weight around the vertices whose inner side shows
INNER_SMOOTH = 10                  # Laplacian passes of the zone weight over the mesh (and of the normals in it)
INNER_TILT = 0.35                  # the vertical component of the shading normals' target in the zone (see below)
INNER_FLAT = 0.8                   # share of the way the shading normals' vertical component goes to its target in the zone
INNER_BAND = (0.0046, 0.0085)      # linear luminance: the inner side's local mean render under its own (flipped) normal
INNER_DARK = 1.05                  # the outside darkens by at most this (beyond what keeps it as with the shell's own normals)
INNER_FLECK = (1.3, 0.3)           # texels whose inner render exceeds INNER_BAND[1] x the first are compressed by this power
INNER_LIMIT = 1.25                 # the outside renders at most this much lighter (the band lifting a dark inside)
INNER_HOOD = (0.022, 0.006, 0.45)  # m from the hood (from, to) over which the inner side the photo does not see darkens by up
#                                    to this share (the hood shades the hair inside it; the shell's lower edge there is cut
#                                    by the hood clearance into polygon notches that showed its dark lining as black blocks)
INNER_HUE = 0.85                   # share of the way its render's chromaticity moves to the photo hair's
# r9b fix pass (blind judges): (1) the tilt also turned normals where the inside already rendered dark (below Kyle's
# right ear: a flat near-black band between the lock and the cheek; under his left ear lobe at n): the normals change
# only where the inside faced the sky clearly more than the outside (INNER_NEED, E_in / E_out under the shell's own
# normals, smoothed over the mesh). (2) The new normals changed texels the photo camera sees (E_FLOOR's delighting is not
# exact for down-facing hair: the lock end against the hood under Kyle's left jaw rendered 2x lighter, a grey-green block,
# and the hair behind that jaw ~5 levels darker at the photo framing): INNER_KEEP_PHOTO bakes the shell once more without
# INNER_LIGHT (a reference pass, ~20 s) and gives the texels the photo framing depends on its render under the new normals
# r9b fix pass, N1 (the black block over the top of Kyle's left ear with the head turned to his right): the photo's dark
# hair just right of that ear's top rim (photo px ~741-762 x 743-774) is the hair hanging BEHIND the ear, but the radial
# shell holds it on the front curtain's lowest lock, 4.5 cm in front of the ear along the photo rays; turned, the lock
# hung over the ear as a black block (and from the side as black lock tips below the hem; slid back along the rays it
# drew a dagger). N1_CLEAR: that lock's faces (the front-most shell, in these photo px, more than N1_CLEAR_FRONT in front
# of the ear rim's depth) are cleared (alpha 0, a strand-wise ragged edge) and hide nothing in the bake, so the layers
# behind them, the ear-top patch and the hair behind the ear, take the photo there
N1_CLEAR = False
N1_CLEAR_X = (734.0, 740.0, 766.0, 772.0)    # photo columns: fading in, full, full, fading out
N1_CLEAR_ROWS = (736.0, 744.0)               # photo rows: fading in from the first (the hair mass above stays)
N1_CLEAR_FRONT = (0.012, 0.022)              # m in front of the left ear rim's depth along the photo ray (fading in)
N1_CLEAR_EDGE = (0.30, 0.40)                 # the edge: cleared where the weight exceeds a + b x strand noise
N1_CLEAR_EAR = 0.08                          # m: the ear within this behind a texel keeps it (see the bake)
INNER_NEED = (0.0075, 0.0100)      # linear luminance: the inside's render without INNER_LIGHT (from the reference pass, per
#                                    vertex) from which the normals change (the hair band's top is INNER_BAND[1]; the E_in /
#                                    E_out ratio alone could not tell the knot above Kyle's right ear (light chips) from the
#                                    hair under his ear lobes (already dark))
INNER_NEED_SMOOTH = 2
INNER_KEEP_PHOTO = True
INNER_KEEP_MAX = 1.25              # ... but its albedo never rises above max(INNER_LIGHT's, the reference's x this) (where the
#                                    photo camera sees the inside, raised to keep its render, the outside lit up from below:
#                                    a light band along the curtain's end above the hood from below Kyle's left ear)
INNER_OUT_SEEN = (0.10, 0.20)     # |cos| toward the photo camera of the outside it sees: from these the normals turn by at
INNER_OUT_MAX = 30.0               # most this (deg; the lock end against the hood under Kyle's left jaw faced down: tilted
#                                    up, its specular caught the sky, a grey-green block at the photo framing whatever its
#                                    colour; excluded outright, the grey chips of the knot above Kyle's right ear came back)
INNER_IN_MAX = 8.0                 # deg: where the photo camera sees the inside (its render kept by INNER_KEEP_PHOTO), the
#                                    normals turn by at most this (turned further, the albedo that keeps the photo framing
#                                    lit the outside up from below: a light band above the hood from below Kyle's left ear)


def right_nape_weight(P, c):
    """Weight (0..1) of points P (character frame) in the zone behind and below Kyle's right ear (RIGHT_NAPE), by
    where the photo camera sees them; c = the star centre."""
    uv, _ = C.project(np.asarray(P, float))
    return ((1.0 - C.smoothstep(RIGHT_NAPE_X[0], RIGHT_NAPE_X[1], uv[:, 0]))
            * C.smoothstep(RIGHT_NAPE_ROWS[0], RIGHT_NAPE_ROWS[1], uv[:, 1])
            * C.smoothstep(RIGHT_NAPE_SIDE[0], RIGHT_NAPE_SIDE[1], c[0] - np.asarray(P, float)[:, 0]))


def left_nape_weight(P, c):
    """Weight (0..1) of points P in the mirrored zone behind and below Kyle's left ear (LEFT_NAPE)."""
    uv, _ = C.project(np.asarray(P, float))
    return (C.smoothstep(LEFT_NAPE_X[0], LEFT_NAPE_X[1], uv[:, 0])
            * C.smoothstep(LEFT_NAPE_ROWS[0], LEFT_NAPE_ROWS[1], uv[:, 1])
            * C.smoothstep(LEFT_NAPE_SIDE[0], LEFT_NAPE_SIDE[1], np.asarray(P, float)[:, 0] - c[0]))


NAPE = RIGHT_NAPE or LEFT_NAPE


def nape_weight(P, c):
    """Weight (0..1) of points P in either nape zone (RIGHT_NAPE, LEFT_NAPE: disjoint, one per side of the star centre)."""
    w = np.zeros(len(np.asarray(P, float).reshape(-1, 3)))
    if RIGHT_NAPE:
        w = w + right_nape_weight(P, c)
    if LEFT_NAPE:
        w = w + left_nape_weight(P, c)
    return np.clip(w, 0.0, 1.0)


def smooth_normals(N, F, w, iters):
    """Vertex normals N (n, 3) smoothed along the mesh's edges (faces F) where w > 0 (each pass moves a normal by w
    toward the normalised sum of itself and its neighbours); unit length; w = 0 keeps a normal exactly."""
    N = np.asarray(N, float)
    w = np.clip(np.asarray(w, float), 0.0, 1.0)
    E = np.unique(np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1), axis=0)
    out = N.copy()
    act = w > 0
    for _ in range(iters):
        acc = out.copy()
        np.add.at(acc, E[:, 0], out[E[:, 1]])
        np.add.at(acc, E[:, 1], out[E[:, 0]])
        acc /= np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1e-12)
        upd = out + (acc - out) * w[:, None]
        upd /= np.maximum(np.linalg.norm(upd, axis=1, keepdims=True), 1e-12)
        out = np.where(act[:, None], upd, out)
    return out


def log(msg):
    print(f'[hair_shell] {msg}', flush=True)


# ----------------------------------------------------------------------------- scene access
def _mesh_world(ob):
    """Evaluated mesh of an object: world vertices (N, 3) float64 and triangles (T, 3)."""
    import bpy
    dg = bpy.context.evaluated_depsgraph_get()
    oe = ob.evaluated_get(dg)
    me = oe.to_mesh()
    me.calc_loop_triangles()
    n = len(me.vertices)
    co = np.empty(n * 3, np.float32)
    me.vertices.foreach_get('co', co)
    tri = np.empty(len(me.loop_triangles) * 3, np.int32)
    me.loop_triangles.foreach_get('vertices', tri)
    oe.to_mesh_clear()
    M = np.asarray(ob.matrix_world, float)
    X = co.reshape(-1, 3).astype(np.float64) @ M[:3, :3].T + M[:3, 3]
    return X, tri.reshape(-1, 3)


def _bvh(parts):
    from mathutils.bvhtree import BVHTree
    Xs, Ts, base = [], [], 0
    for X, T in parts:
        Xs.append(X)
        Ts.append(T + base)
        base += len(X)
    X = np.vstack(Xs)
    T = np.vstack(Ts)
    return BVHTree.FromPolygons([tuple(p) for p in X], [tuple(int(i) for i in t) for t in T]), X, T


def _cast_many(bvh, origins, dirs, dist, normals=False):
    """First-hit distance per ray (nan on a miss) [and the hit's normal]."""
    from mathutils import Vector
    out = np.full(len(origins), np.nan)
    nrm = np.zeros((len(origins), 3))
    for i, (o, d) in enumerate(zip(origins, dirs)):
        hit = bvh.ray_cast(Vector(o), Vector(d), dist)
        if hit[0] is not None:
            out[i] = hit[3]
            nrm[i] = hit[1]
    return (out, nrm) if normals else out


# ----------------------------------------------------------------------------- sphere helpers
def icosphere(subdiv):
    import bmesh
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=subdiv, radius=1.0)
    D = np.array([v.co[:] for v in bm.verts], float)
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    F = np.array([[v.index for v in f.verts] for f in bm.faces], int)
    bm.free()
    E = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    E = np.unique(np.sort(E, 1), axis=0)
    return D, F, E


def smooth_field(f, E, iters, lam=0.5, mask=None, fixed=None):
    """Laplacian smoothing of a per-vertex field (N,) or (N, K) over edges E (only within mask)."""
    f = np.array(f, float)
    n = len(f)
    if mask is None:
        mask = np.ones(n, bool)
    em = mask[E[:, 0]] & mask[E[:, 1]]
    Ee = E[em]
    for _ in range(iters):
        s = np.zeros_like(f)
        c = np.zeros(n)
        np.add.at(s, Ee[:, 0], f[Ee[:, 1]])
        np.add.at(s, Ee[:, 1], f[Ee[:, 0]])
        np.add.at(c, Ee[:, 0], 1)
        np.add.at(c, Ee[:, 1], 1)
        ok = (c > 0) & mask
        if fixed is not None:
            ok &= ~fixed
        avg = s[ok] / (c[ok][:, None] if f.ndim == 2 else c[ok])
        f[ok] = (1 - lam) * f[ok] + lam * avg
    return f


def _extrapolate(f, valid, E, iters):
    """Extend a per-vertex field from the valid vertices outward ring by ring (mean of the valid
    neighbours). Returns the field (NaN where not reached) and the ring index (0 on valid, inf beyond)."""
    f = np.where(valid, f, np.nan).astype(float)
    v = valid.copy()
    hops = np.where(valid, 0.0, np.inf)
    a, b = E[:, 0], E[:, 1]
    for k in range(iters):
        s = np.zeros(len(f))
        cn = np.zeros(len(f))
        np.add.at(s, a, np.where(v[b], np.nan_to_num(f[b]), 0.0)); np.add.at(cn, a, v[b])
        np.add.at(s, b, np.where(v[a], np.nan_to_num(f[a]), 0.0)); np.add.at(cn, b, v[a])
        new = ~v & (cn > 0)
        if not new.any():
            break
        f[new] = s[new] / cn[new]
        hops[new] = k + 1
        v |= new
    return f, hops


def _erode(m, n):
    for _ in range(n):
        e = m.copy()
        e[1:] &= m[:-1]; e[:-1] &= m[1:]; e[:, 1:] &= m[:, :-1]; e[:, :-1] &= m[:, 1:]
        m = e
    return m


def _dilate(m, n):
    for _ in range(n):
        g = m.copy()
        g[1:] |= m[:-1]; g[:-1] |= m[1:]; g[:, 1:] |= m[:, :-1]; g[:, :-1] |= m[:, 1:]
        m = g
    return m


def _dist_to(m, n):
    """Distance (px, octagonal metric ~ Euclidean) from every pixel to the set m, up to n (n + 1 beyond)."""
    d = np.full(m.shape, float(n + 1))
    cur = m.copy()
    d[cur] = 0.0
    for k in range(1, n + 1):
        nb = cur.copy()
        nb[1:] |= cur[:-1]; nb[:-1] |= cur[1:]; nb[:, 1:] |= cur[:, :-1]; nb[:, :-1] |= cur[:, 1:]
        if k % 2 == 0:
            nb[1:, 1:] |= cur[:-1, :-1]; nb[1:, :-1] |= cur[:-1, 1:]
            nb[:-1, 1:] |= cur[1:, :-1]; nb[:-1, :-1] |= cur[1:, 1:]
        d[nb & ~cur] = k
        cur = nb
    return d


def signed_distance(m, n=40):
    """Signed distance to the edge of mask m (px; > 0 inside), smoothed a little for sampling."""
    inside = _dist_to(~m, n) - 0.5
    outside = _dist_to(m, n) - 0.5
    return C.gaussian_blur(np.where(m, inside, -outside), 0.8)


def _pad(img, valid, iters):
    """Extend img (H, W, K) from the valid texels outward by iters texels (mean of valid neighbours)."""
    img = img.copy()
    valid = valid.copy()
    for _ in range(iters):
        acc = np.zeros_like(img)
        cnt = np.zeros(valid.shape)
        for sh_ in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            sv = np.roll(valid, sh_, (0, 1))
            acc += np.where(sv[..., None], np.roll(img, sh_, (0, 1)), 0.0)
            cnt += sv
        new = ~valid & (cnt > 0)
        img[new] = acc[new] / cnt[new][:, None]
        valid |= new
    return img


def _fill_small_holes(m, max_px):
    """Fill enclosed non-mask components smaller than max_px (sheen specks inside the hair)."""
    from collections import deque
    H, W = m.shape
    inv = ~m
    seen = np.zeros_like(m)
    out = m.copy()
    ys, xs = np.nonzero(inv)
    for y0, x0 in zip(ys, xs):
        if seen[y0, x0]:
            continue
        q = deque([(y0, x0)])
        seen[y0, x0] = True
        comp = []
        border = False
        while q:
            a, b = q.popleft()
            comp.append((a, b))
            if len(comp) > max_px:
                border = True
            if a in (0, H - 1) or b in (0, W - 1):
                border = True
            for c_, d_ in ((a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)):
                if 0 <= c_ < H and 0 <= d_ < W and inv[c_, d_] and not seen[c_, d_]:
                    seen[c_, d_] = True
                    q.append((c_, d_))
        if not border:
            for a, b in comp:
                out[a, b] = True
    return out


def corner_islands(hair, L, Xg, Yg):
    """The eyes' outer corners in photo space: (the hair mask's components that reach within CORNER_PX of an outer
    canthus and hold at most CORNER_ISLAND_PX px, the discs of CORNER_PX about the outer canthi). The lashes converging
    on the canthus and their shadow are as dark as hair: past the eye cut (4 px) the colour mask kept them as islands
    (Kyle's left: 41 px, 3-13 px out; right: 5 px). The shell grew a tab there, opaque by the matte and 7-11 mm off
    the skin (the curtain's radius): seen from +30..+90 deg a flat brown blob below the outer lash ends (the head's
    texture carries the photo's corner: face_texture CANTHUS_ZONE_PX, JUNCTION_PX)."""
    from collections import deque
    H, W = hair.shape
    disc = np.zeros_like(hair)
    for k in ('eye_R', 'eye_L'):
        o = np.array(L[k]['outer'], float)
        disc |= np.hypot(Xg - o[0], Yg - o[1]) < CORNER_PX
    isl = np.zeros_like(hair)
    done = np.zeros_like(hair)
    for y0, x0 in zip(*np.nonzero(hair & disc)):
        if done[y0, x0]:
            continue
        q, comp = deque([(y0, x0)]), {(y0, x0)}
        while q and len(comp) <= CORNER_ISLAND_PX:
            a, b = q.popleft()
            for p in ((a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)):
                if 0 <= p[0] < H and 0 <= p[1] < W and hair[p] and p not in comp:
                    comp.add(p)
                    q.append(p)
        ys, xs = (list(v) for v in zip(*comp))
        done[ys, xs] = True
        if len(comp) <= CORNER_ISLAND_PX:
            isl[ys, xs] = True
    return isl, disc


def outer_canthi(Xh):
    """The outer canthi on KM_Head (character frame): the front-most head vertex projecting within 2 px of each
    landmark (eye_R, eye_L 'outer')."""
    L = C.landmarks()
    uv, dep = C.project(Xh)
    out = []
    for k in ('eye_R', 'eye_L'):
        near = np.nonzero(np.linalg.norm(uv - np.array(L[k]['outer'], float), axis=1) < 2.0)[0]
        if len(near):
            out.append(Xh[near[np.argmin(dep[near])]])
    return np.array(out).reshape(-1, 3)


def corner_radius(r, D, c, r_head, r_min, E, Xh, sdf):
    """Near the eyes' outer canthi the shell's edge lies on the temple skin: CORNER_CLEAR off it (never inside r_min)
    within CORNER_ZONE_MM[0] of a canthus and CORNER_EDGE_PX[0] of the photo's hair edge (sdf at the shell's own
    projection), back at its own radius by CORNER_ZONE_MM[1] / CORNER_EDGE_PX[1] (the hair's volume returns inside
    the curtain). There the edge stood at the curtain's radius (7-11 mm off the skin: the cards' surface continued,
    over a clearance that the eyeballs' bulge inflated): seen from +30..+90 deg it lay across the outer corner and the
    outer lashes, and the photo camera's projection of its place fell 7-10 px lateral of the skin under it, so the
    photo cut it short of the photo's own hair (existence: s_h)."""
    can = outer_canthi(Xh)
    if not len(can):
        C.degraded('hair_shell', 'outer canthi not found on KM_Head: the shell keeps its radius at the eyes\' corners')
        return r
    ok = np.isfinite(r_head) & np.isfinite(r_min) & np.isfinite(r)
    Ph = c + D * np.where(ok, r_head, 0.1)[:, None]
    dv = Ph[:, None, :] - can[None, :, :]
    dv[..., 2] *= np.where(dv[..., 2] > 0, CORNER_UP, 1.0)
    dmin = np.min(np.linalg.norm(dv, axis=2), axis=1) * 1000.0
    uv, _ = C.project(c + D * np.where(ok, r, 0.1)[:, None])
    s_in = C.sample_bilinear(sdf[..., None], uv)[:, 0]
    w = np.where(ok, (1.0 - C.smoothstep(CORNER_ZONE_MM[0], CORNER_ZONE_MM[1], dmin))
                 * (1.0 - C.smoothstep(CORNER_EDGE_PX[0], CORNER_EDGE_PX[1], s_in)), 0.0)
    r_lo = smooth_field(np.where(ok, r_head + CORNER_CLEAR, 0.1), E, 3, mask=ok)
    r_lo = np.where(ok, np.maximum(r_lo, r_min), r)
    return np.where(ok & (w > 0), np.minimum(r, r + (r_lo - r) * w), r)


# ----------------------------------------------------------------------------- photo sources
def photo_sources():
    """Photo-space images: hair colour pushed out from the hair interior (no sky or skin at the
    edges) and its blurred version, a soft alpha matte of the hair (wisps over the skin included),
    the hair mask, its signed distance (px; also of the colour classifier's hair alone), the skin
    zone, the zones where the shell carries the photo itself (part, hair/skin edge), the exposed
    zones (ear tops, Kyle's left jaw edge), the trust in the photo's hair colour (photo_trust), the
    dense side hair, the outline the shell is fitted to and the band's strand coordinate."""
    photo = C.photo()
    hair_strict = C.read_mask('hair') > 0.5
    # the colour classifier loses hair in front of the dark trees (the curtains beside the ears);
    # the traced person outline does not: inside it, above the collar, whatever is not skin, face,
    # ears or clothing is hair
    from head import point_in_poly
    H_, W_ = hair_strict.shape
    Yg, Xg = np.mgrid[0:H_, 0:W_] + 0.5
    L = C.landmarks()
    ears = np.zeros_like(hair_strict)
    for k in ('ear_L', 'ear_R'):
        e = L[k]
        ears |= point_in_poly(Xg, Yg, np.array(e['outer'] + [e['attach_bottom'], e['attach_top']], float))
    skinish = (C.read_mask('skin') > 0.5) | (C.read_mask('face') > 0.5) | _dilate(ears, 1)
    other = skinish | (C.read_mask('hoodie') > 0.5) | (C.read_mask('tee') > 0.5)
    hair = hair_strict | ((C.read_mask('person') > 0.5) & ~other & (Yg < 960))
    hair = _fill_small_holes(hair, 60)
    eyes = np.zeros_like(hair)
    for k in ('eye_R', 'eye_L'):
        e = L[k]
        eyes |= point_in_poly(Xg, Yg, np.array(e['upper'] + e['lower'][::-1], float))
    hair &= ~_dilate(eyes, 4)          # (the colour mask holds islands at the eyes' outer corners)
    corner_isl, corner = corner_islands(hair, L, Xg, Yg)
    hair &= ~corner_isl                # (... reaching further out: corner_islands)
    lum = photo @ np.array([0.2126, 0.7152, 0.0722])
    r_, g_, b_ = photo[..., 0], photo[..., 1], photo[..., 2]
    # hair colour only from pixels that look like Kyle's hair (dark, red >= green, red ~>= blue):
    # thin strands over the trees (green), the sky (pink, bright) or the house (blue-grey) are left out
    # (Kyle's hair is a dark red-violet brown: blue ~>= green; dry grass and trees are not)
    hue_ok = (r_ >= g_) & (r_ + 0.015 >= b_) & (b_ >= 0.85 * g_)
    core = _erode(hair_strict, 2) & (lum < 0.20) & hue_ok
    # the curtains over the dark trees (the traced outline's hair) are near-black in the photo: their
    # own dark pixels count too (else the strict hair's lighter colour spreads over them), but only the
    # clearly red ones (the dark trees and the olive mix of thin strands over them are not hair colour)
    core |= _erode(hair, 2) & ~hair_strict & (lum < 0.10) & hue_ok & (r_ >= 1.15 * g_)
    col = FT.push_pull(np.where(core[..., None], photo, 0.0), core.astype(float), wrap_x=False)
    # blurred colour (grazing views): blurred in linear light from the core pixels only
    lin = C.srgb_to_linear(photo)
    wb = C.gaussian_blur(core.astype(float), PHOTO_BLUR_PX)
    cb = C.gaussian_blur(np.where(core[..., None], lin, 0.0), PHOTO_BLUR_PX)
    col_blur_lin = np.where((wb > 0.05)[..., None], cb / np.maximum(wb, 1e-6)[..., None], C.srgb_to_linear(col))
    col_blur = C.linear_to_srgb(col_blur_lin)
    # soft matte: where the photo is as dark as the local hair it is hair, as bright as the local
    # non-hair (skin, sky, ears) it is not; the binary mask decides away from its edge and wherever
    # the background is too dark to tell hair from it (trees behind the side hair)
    hair_l = FT.push_pull(np.where(core[..., None], lum[..., None], 0.0), core.astype(float), wrap_x=False)[..., 0]
    bgm = _erode(~hair, 3)
    bg_l = FT.push_pull(np.where(bgm[..., None], lum[..., None], 0.0), bgm.astype(float), wrap_x=False)[..., 0]
    contrast = bg_l - hair_l
    soft = np.clip((bg_l - lum) / np.maximum(contrast, 0.04), 0.0, 1.0)
    band = _dilate(hair, 4) & ~_erode(hair, 4) & (contrast > 0.10)
    alpha = np.where(band, soft, hair.astype(float))
    alpha = np.where(_dilate(hair, 4), alpha, 0.0)
    # the part (hair.py's WEDGE, photo px): the shell covers it and a luminance matte keeps the fine
    # dark wisps across it (the binary mask left a bare, hard-edged wedge of skin)
    part = np.zeros_like(hair)
    try:
        (ax, ay), (bx, by) = HR.WEDGE
        ab = np.array([bx - ax, by - ay])
        t_ = np.clip(((Xg - ax) * ab[0] + (Yg - ay) * ab[1]) / float(ab @ ab), -0.25, 1.35)
        dpart = np.hypot(Xg - (ax + t_ * ab[0]), Yg - (ay + t_ * ab[1]))
        part = (dpart < PART_PX) & ~hair & _dilate(hair, PART_PX) & (contrast > 0.10)
    except Exception as e:  # pragma: no cover
        C.degraded('hair_shell', 'part zone unavailable (hair.WEDGE): the part shows as a bare, hard-edged wedge', e)
    # The wisps there are a pixel or two wide and barely darker than the skin under them: no matte
    # keeps them. The shell carries the part as the photo shows it instead (skin and wisps, opaque;
    # it lies a few mm over the forehead, which does not show from any angle the head turns to)
    col = np.where(part[..., None], photo, col)
    col_blur = np.where(part[..., None], photo, col_blur)
    alpha = np.where(part, 1.0, alpha)
    person = C.read_mask('person') > 0.5
    clothes = (C.read_mask('hoodie') > 0.5) | (C.read_mask('tee') > 0.5)
    # wisps over the skin: dark strands the colour mask misses (beside the eyes' outer corners, over the
    # temples and the cheeks), grown from the hair through pixels the matte calls mostly hair; never the
    # eyes or the brows (as dark as hair, not hair)
    feat = eyes.copy()
    for k in ('brow_R', 'brow_L'):
        feat |= point_in_poly(Xg, Yg, np.array(L[k]['polygon'], float))
    feat = _dilate(feat, 5) | corner   # (nor the eyes' outer corners: corner_islands)
    wisp_ok = (soft > WISP_MATTE) & ~hair & ~feat & (contrast > 0.10) & skinish & ~clothes
    wisps = hair.copy()
    for _ in range(WISP_PX):
        wisps = wisps | (_dilate(wisps, 1) & wisp_ok)
    wisps &= ~hair
    # the matte also draws the wisps (soft over the skin near the hair, not only within 4 px of the mask)
    wband = _dilate(hair | wisps, 4) & ~_erode(hair, 4) & (contrast > 0.10) & skinish_near(skinish, hair)
    alpha = np.where(wband & ~part, soft, alpha)
    # along the skin the matte's 0.5 contour is a 1-px stair-step at the photo's resolution: blur it a
    # little there (the wisps stay)
    near_skin = _dilate(skinish, 3) & ~part
    alpha = np.where(near_skin, np.minimum(np.maximum(C.gaussian_blur(alpha, EDGE_BLUR_PX), 0.0), 1.0), alpha)
    sdf = signed_distance(hair | part | wisps, 40)
    # the colour classifier's hair alone (the traced outline also takes in the ear's rim beside the landmark
    # polygon): what decides over the ear tops
    sdf_strict = signed_distance(_fill_small_holes(hair_strict & ~_dilate(eyes, 4), 60) | part | wisps, 40)
    skin_zone = _dilate(skinish, SKIN_ZONE_PX)
    # where the photo decides the matte at any angle: near anything of Kyle that is not hair or
    # clothes (skin, face, and the ears' tops the masks miss); not along the outline against the
    # background (see build: grazing parts there keep alpha 1, or the side shows holes)
    matte_zone = skin_zone | _dilate(person & ~hair & ~clothes, SKIN_ZONE_PX)
    # along the skin (fringe tips, part, temples, cheeks, ear tops) the shell carries the photo itself,
    # opaque down to the matte's EDGE_CUT: the photo's own soft hair-to-skin ramp shows (no hard cut at the
    # matte's 0.5 with KM_Head's fill under the rest)
    edge_photo = _dilate(skinish, 2) & _dilate(hair | wisps | part, 6) & ~_dilate(clothes, 3)
    # exposed zones the photo cannot settle from the skin under the shell: the ear tops (the hair falls
    # over the helix the photo shows below it) and the lock in front of Kyle's left jaw edge
    ear_zone = np.zeros_like(hair)
    for k in ('ear_L', 'ear_R'):
        e = L[k]
        poly = np.array(e['outer'] + [e['attach_bottom'], e['attach_top']], float)
        ear_zone |= _dilate(point_in_poly(Xg, Yg, poly), EAR_ZONE_PX) & (Yg < poly[:, 1].min() + EAR_ZONE_ROWS)
    jaw = np.array(L['face_outline']['L'], float)
    jaw_d = np.full(hair.shape, np.inf)
    for (x0, y0), (x1, y1) in zip(jaw[:-1], jaw[1:]):
        ab = np.array([x1 - x0, y1 - y0])
        t_ = np.clip(((Xg - x0) * ab[0] + (Yg - y0) * ab[1]) / float(ab @ ab), 0.0, 1.0)
        jaw_d = np.minimum(jaw_d, np.hypot(Xg - (x0 + t_ * ab[0]), Yg - (y0 + t_ * ab[1])))
    jaw_zone = (jaw_d < JAW_ZONE_PX) & (Yg > JAW_ZONE_ROWS[0]) & (Yg < JAW_ZONE_ROWS[1])
    trust, d_in = photo_trust(photo, hair, person, Yg)
    # the dense side hair (the synthesized band's colour and strand statistics): clean hair beside the
    # band, below the temples, away from the face
    dense_side = (hair & (trust > 0.97) & (Yg > DENSE_ROWS[0]) & (Yg < DENSE_ROWS[1]) & (d_in > BAND_PX[1])
                  & (d_in < BAND_PX[1] + 60.0) & ~_dilate(skinish, 10))
    # the outline the shell is fitted to: the traced outline's hair, except beside Kyle's left ear where the
    # side curtain ends: there the traced outline's thin outer strands over the light house are no solid hair
    # (they made a rounded blob): the colour classifier's hair decides
    lum_lin = C.srgb_to_linear(photo) @ LUM
    e = L['ear_L']
    poly = np.array(e['outer'] + [e['attach_bottom'], e['attach_top']], float)
    ear_rows = (Yg > poly[:, 1].min() - 30.0) & (Yg < poly[:, 1].max()) & (Xg > poly[:, 0].mean())
    light = C.gaussian_blur(lum_lin, 2.0) >= FIT_DARK
    hair_fit = _fill_small_holes(np.where(ear_rows & light, hair_strict & ~_dilate(eyes, 4), hair), 60)
    # the band's strands run along the outline's broad curve: their across coordinate is the distance (along
    # the row) to the person outline smoothed over ~20 rows (its small bumps would make contour lines)
    xl = np.array([np.nonzero(row)[0].min() if row[:int(MID_X)].any() else np.nan for row in person], float)
    xr = np.array([np.nonzero(row)[0].max() if row[int(MID_X):].any() else np.nan for row in person], float)
    rows = np.arange(len(xl), dtype=float)
    def _smooth_rows(x):
        ok = np.isfinite(x)
        xi = np.interp(rows, rows[ok], x[ok]) if ok.any() else np.zeros_like(rows)
        k = np.exp(-0.5 * (np.arange(-60, 61) / 20.0) ** 2)
        return np.convolve(np.pad(xi, 60, mode='edge'), k / k.sum(), mode='valid')
    xl_s, xr_s = _smooth_rows(xl), _smooth_rows(xr)
    d_out = np.where(Xg < MID_X, Xg - xl_s[:, None], xr_s[:, None] - Xg)
    return dict(col=col, col_blur=col_blur, alpha=alpha, hair=hair, hair_core=_erode(hair, 2), sdf=sdf,
                skin_zone=skin_zone, matte_zone=matte_zone, part=part, wisps=wisps, edge_photo=edge_photo,
                ear_zone=ear_zone, jaw_zone=jaw_zone, trust=trust, dense_side=dense_side, d_out=d_out, photo=photo,
                sdf_strict=sdf_strict, hair_fit=hair_fit,
                skinish=skinish, person=person)


def skinish_near(skinish, hair):
    """Pixels whose surroundings hold both skin and hair (the hair/skin boundary, not the outline)."""
    return _dilate(skinish, 6) & _dilate(hair, 6)


def photo_trust(photo, hair, person, Yg):
    """Per photo px: 1 where the photo's hair colour is Kyle's hair, 0 where it is mixed with the
    background behind thin strands (sky, the hill, the trees, the house) -> the shell synthesizes the
    dense hair there. Along the side outline (BAND_PX inside the person outline) always synthesized;
    within EXPOSED_PX of it and below the ear lobes, by how much background a pixel holds (a matting
    projection between the local clean hair and the local background) and by its hue (Kyle's hair is
    red-dominant; olive / neutral / blue-grey pixels there are background mixes)."""
    lin = C.srgb_to_linear(photo)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    lum = lin @ LUM
    clean = _erode(hair, 3) & (lum < 0.03) & (r >= 1.3 * g) & (b <= 1.05 * r) & (b >= 0.8 * g)
    bgm = _erode(~person, 3)
    bgc = FT.push_pull(np.where(bgm[..., None], lin, 0.0), bgm.astype(float), wrap_x=False)
    hc = FT.push_pull(np.where(clean[..., None], lin, 0.0), clean.astype(float), wrap_x=False)
    dv = bgc - hc
    a_mix = 1.0 - np.clip(np.sum((lin - hc) * dv, -1) / np.maximum(np.sum(dv * dv, -1), 1e-6), 0.0, 1.0)
    t_hue = C.smoothstep(1.10, 1.30, r / np.maximum(g, 1e-6)) * C.smoothstep(1.10, 0.95, b / np.maximum(r, 1e-6))
    t_mix = C.smoothstep(TRUST_MIX[0], TRUST_MIX[1], a_mix)
    d_in = _dist_to(~person, 60)
    sides = C.smoothstep(BAND_ROWS[0], BAND_ROWS[1], Yg)
    t_geo = 1.0 - sides * (1.0 - C.smoothstep(BAND_PX[0], BAND_PX[1], d_in))
    expo = sides * np.clip(C.smoothstep(EXPOSED_PX + 20.0, EXPOSED_PX, d_in) + C.smoothstep(LOBE_ROWS[0], LOBE_ROWS[1], Yg), 0, 1)
    trust = np.where(hair, t_geo * (1.0 - expo * (1.0 - t_mix * t_hue)), 1.0)
    return np.clip(C.gaussian_blur(trust, 1.5), 0.0, 1.0), d_in


# ----------------------------------------------------------------------------- strand noise
def strand_noise(phi, s, seed=5):
    """Hair-like noise at scattered points: fast across the flow (azimuth phi about the crown axis),
    slow along it (s, metres from the crown). Values ~0..1."""
    rng = np.random.default_rng(seed)
    out = np.zeros(len(phi))
    tot = 0.0
    for n_phi, cell_s, amp in ((900, 0.030, 1.0), (380, 0.050, 0.6), (2200, 0.018, 0.35)):
        R = rng.random((n_phi, 64))
        a = (phi % (2 * math.pi)) / (2 * math.pi) * n_phi
        b = np.clip(s / cell_s, 0, 62.999)
        i0 = np.floor(a).astype(int) % n_phi
        i1 = (i0 + 1) % n_phi
        j0 = np.floor(b).astype(int)
        fa = a - np.floor(a)
        fb = b - j0
        fa = fa * fa * (3 - 2 * fa)
        fb = fb * fb * (3 - 2 * fb)
        v = (R[i0, j0] * (1 - fa) + R[i1, j0] * fa) * (1 - fb) + (R[i0, j0 + 1] * (1 - fa) + R[i1, j0 + 1] * fa) * fb
        out += amp * v
        tot += amp
    return out / tot


def _vnoise_periodic(a, b, n_a, seed, wrap_b=64):
    """Smooth 2-D value noise, periodic in a with n_a cells (a in cells, b in cells). Values 0..1."""
    rng = np.random.default_rng(seed)
    R = rng.random((n_a, wrap_b))
    i0 = np.floor(a).astype(int)
    j0 = np.floor(b).astype(int)
    fa = a - i0
    fb = b - j0
    fa = fa * fa * (3 - 2 * fa)
    fb = fb * fb * (3 - 2 * fb)
    i0m, i1m = i0 % n_a, (i0 + 1) % n_a
    j0m, j1m = j0 % wrap_b, (j0 + 1) % wrap_b
    return ((R[i0m, j0m] * (1 - fa) + R[i1m, j0m] * fa) * (1 - fb)
            + (R[i0m, j1m] * (1 - fa) + R[i1m, j1m] * fa) * fb)


def lock_field(phi, s, rho):
    """Hair locks on the unseen shell, as seen off-axis: the strands' direction is the flow away from the crown
    (azimuth phi about the crown axis, s metres from the crown, rho metres from its axis). Returns
    (clump, fine, calm): clump 0..1 (lock-scale brightness, LOCK_OCTAVES: darker gaps between
    locks), fine 0..1 (strands inside the locks, wavy, band-limited to LOCK_FINE_MIN wide), calm 0..1 (0 within
    the crown whorl, where the flow converges: no starburst)."""
    two_pi = 2 * math.pi
    # the strands wander a little across the flow (no ruler-straight stripes)
    wav = (0.0016 * np.sin(s / 0.011 + 2.0 * _vnoise_periodic(phi / two_pi * 23.0, s / 0.06, 23, 41))
           + 0.0009 * np.sin(s / 0.0047 + 6.0 * _vnoise_periodic(phi / two_pi * 57.0, s / 0.03, 57, 43)))
    # (a gentle twist about the whorl: its strands spiral out instead of radiating)
    phw = phi + wav / LOCK_RHO + LOCK_TWIST * np.exp(-s / 0.05)
    u = (phw % two_pi) / two_pi
    clump = np.zeros(len(phi))
    tot = 0.0
    for k, (w, L, amp) in enumerate(LOCK_OCTAVES):
        n = max(int(round(two_pi * LOCK_RHO / w)), 3)
        v = _vnoise_periodic(u * n, s / L, n, 61 + k)
        # each cell a lock: bright in the middle, a darker gap toward its neighbours
        clump += amp * C.smoothstep(0.18, 0.82, v)
        tot += amp
    clump /= tot
    fine = np.zeros(len(phi))
    tot = 0.0
    for k, (w, L, amp) in enumerate(LOCK_FINE):
        n = max(int(round(two_pi * LOCK_RHO / w)), 3)
        # band-limited: where rho shrinks toward the crown the cells narrow; they fade out below LOCK_FINE_MIN
        amp_t = amp * C.smoothstep(LOCK_FINE_MIN, 2.0 * LOCK_FINE_MIN, w * rho / LOCK_RHO)
        fine += amp_t * (_vnoise_periodic(u * n, s / L, n, 71 + k) - 0.5)
        tot += amp
    fine = 0.5 + fine / tot
    calm = C.smoothstep(CROWN_CALM[0], CROWN_CALM[1], s)
    return clump, fine, calm


def lock_ends(phi, s, rho, Dc, seed=83, layers=None, end_len=None, fray_amp=None):
    """Alpha of the unseen hair along its open lower boundary (Dc metres above it, along the mesh): pointed locks
    of different lengths in two layers (END_LAYERS: the outer locks reach the boundary or end up to ~16 mm above
    it, the layer under them ends higher and closes the gaps), soft-edged (END_SOFT: the alpha test then cuts
    smooth sub-texel contours, no texel blocks). layers / end_len / fray_amp: another set (the ear hem's)."""
    layers = END_LAYERS if layers is None else layers
    END_LEN_ = END_LEN if end_len is None else end_len
    END_FRAY_ = END_FRAY if fray_amp is None else fray_amp
    two_pi = 2 * math.pi
    out = np.zeros(len(phi))
    rng = np.random.default_rng(seed)
    soft = END_SOFT / np.maximum(rho, 0.02)
    for pitch, (w0, w1), (t0, t1, tpow), (a0, a1) in layers:
        n = max(int(round(two_pi * LOCK_RHO / pitch)), 3)
        cen = (np.arange(n) + 0.5 + rng.uniform(-0.3, 0.3, n)) / n            # lock centres (fraction of a turn)
        hw = rng.uniform(w0, w1, n) * 0.5 / LOCK_RHO                           # half-widths (rad at LOCK_RHO)
        tip = t0 + (t1 - t0) * rng.random(n) ** tpow                           # where its point ends (m above)
        # (every lock is full width below END_LEN: no line where the gaps would stop)
        tap = np.minimum(rng.uniform(a0, a1, n), END_LEN_ - 0.002 - tip)
        bend = rng.uniform(-1.0, 1.0, n) * 0.0025 / LOCK_RHO                   # the points curve a little sideways
        u = (phi % two_pi) / two_pi
        k0 = np.floor(u * n).astype(int)
        # (the points fray: the strands in them end at different lengths)
        n_f = int(round(two_pi * LOCK_RHO / 0.0008))
        fray = _vnoise_periodic(u * n_f, Dc / 0.004, n_f, seed + 7 + n)
        for dk in (-1, 0, 1):
            k = (k0 + dk) % n
            f = np.clip((Dc - tip[k]) / tap[k], 0.0, 1.0)
            d = u - cen[k] - bend[k] * (1.0 - f) ** 2 / two_pi
            d = (d + 0.5) % 1.0 - 0.5                                          # wrapped (turns)
            dist = np.abs(d) * two_pi                                          # rad
            half = hw[k] * f ** LOCK_TIP_POW * (1.0 - END_FRAY_ * (1.0 - f) * fray)
            out = np.maximum(out, C.smoothstep(-soft, soft, half - dist))
    return np.where(Dc >= END_LEN_, 1.0, np.clip(out, 0.0, 1.0))


def hem_locks(phi, rho, Dc, seed=97):
    """Alpha of the hair's hem around the ears (Dc metres above its lower boundary, along the mesh; phi the azimuth about
    the crown axis, rho the distance from it): tapered locks a little wider than their pitch (they overlap), tips up to
    4 mm above the boundary, and a layer under them ending 3-6 mm up that closes the gaps between their tips
    (HEM_LAYERS): a smooth, slightly wavy hem with lock-scale tips, opaque from HEM_LEN up."""
    two_pi = 2 * math.pi
    rng = np.random.default_rng(seed)
    u = (phi % two_pi) / two_pi
    out = np.zeros(len(phi))
    soft = END_SOFT / np.maximum(rho, 0.02)
    for pitch, (w0, w1), (t0, t1), (a0, a1) in HEM_LAYERS:
        n = max(int(round(two_pi * LOCK_RHO / pitch)), 3)
        cen = (np.arange(n) + 0.5 + rng.uniform(-0.25, 0.25, n)) / n
        hw = rng.uniform(w0, w1, n) * 0.5 / LOCK_RHO
        tip = rng.uniform(t0, t1, n)
        tap = rng.uniform(a0, a1, n)
        bend = rng.uniform(-1.0, 1.0, n) * 0.0015 / LOCK_RHO
        k0 = np.floor(u * n).astype(int)
        for dk in (-1, 0, 1):
            k = (k0 + dk) % n
            f = np.clip((Dc - tip[k]) / tap[k], 0.0, 1.0)
            d = u - cen[k] - bend[k] * (1.0 - f) ** 2 / two_pi
            d = (d + 0.5) % 1.0 - 0.5
            dist = np.abs(d) * two_pi
            # (blunt tips: a point thinner than ~1 mm breaks into single-pixel specks up close)
            half = hw[k] * (HEM_TIP + (1.0 - HEM_TIP) * f ** 0.6)
            out = np.maximum(out, C.smoothstep(-soft, soft, half - dist) * C.smoothstep(0.0, 0.25, f))
    return np.where(Dc >= HEM_LEN, 1.0, np.clip(out, 0.0, 1.0))


def seen_tips(phi, rho, Dc, seed=131):
    """Alpha factor of the seen hem's last mm (SEEN_TIPS): pointed lock tips of different lengths (SEEN_TIP_LAYERS, the
    second layer closes the gaps a few mm up), 1 from SEEN_TIP_LEN up. Dc: m above the hem's lower boundary (mesh)."""
    two_pi = 2 * math.pi
    rng = np.random.default_rng(seed)
    u = (phi % two_pi) / two_pi
    out = np.zeros(len(phi))
    soft = END_SOFT / np.maximum(rho, 0.02)
    for pitch, (w0, w1), (t0, t1), (a0, a1) in SEEN_TIP_LAYERS:
        n = max(int(round(two_pi * LOCK_RHO / pitch)), 3)
        cen = (np.arange(n) + 0.5 + rng.uniform(-0.3, 0.3, n)) / n
        hw = rng.uniform(w0, w1, n) * 0.5 / LOCK_RHO
        tip = rng.uniform(t0, t1, n)
        tap = rng.uniform(a0, a1, n)
        bend = rng.uniform(-1.0, 1.0, n) * 0.0010 / LOCK_RHO
        k0 = np.floor(u * n).astype(int)
        for dk in (-1, 0, 1):
            k = (k0 + dk) % n
            f = np.clip((Dc - tip[k]) / tap[k], 0.0, 1.0)
            d = u - cen[k] - bend[k] * (1.0 - f) ** 2 / two_pi
            d = (d + 0.5) % 1.0 - 0.5
            dist = np.abs(d) * two_pi
            half = hw[k] * (0.15 + 0.85 * f ** 0.7)
            out = np.maximum(out, C.smoothstep(-soft, soft, half - dist) * C.smoothstep(0.0, 0.2, f))
    return np.where(Dc >= SEEN_TIP_LEN, 1.0, np.clip(out, 0.0, 1.0))


def strand_noise_px(a, b, seed=17):
    """Strand noise in photo px: fine across (a = x), long along (b = y). Values ~0..1."""
    rng = np.random.default_rng(seed)
    out = np.zeros(len(a))
    tot = 0.0
    for pa, pb, amp in BAND_STRANDS:
        R = rng.random((1024, 64))
        A = a / pa
        B = b / pb
        i0 = np.floor(A).astype(int)
        j0 = np.floor(B).astype(int)
        fa = A - i0
        fb = B - j0
        fa = fa * fa * (3 - 2 * fa)
        fb = fb * fb * (3 - 2 * fb)
        i0m, i1m = i0 % 1024, (i0 + 1) % 1024
        j0m, j1m = j0 % 64, (j0 + 1) % 64
        v = (R[i0m, j0m] * (1 - fa) + R[i1m, j0m] * fa) * (1 - fb) + (R[i0m, j1m] * (1 - fa) + R[i1m, j1m] * fa) * fb
        out += amp * v
        tot += amp
    return out / tot


# ----------------------------------------------------------------------------- smooth cut
def clip_faces(F, e, D, r):
    """Marching triangles: the part of the faces F where the per-vertex field e > 0, each face cut
    along the zero level (linear on its edges). Returns per new vertex: direction, radius, source
    (i, j, t) and triangles. Cut vertices are shared between neighbouring faces."""
    pos = e > 0
    vid = {}
    Vd, Vr, Vsrc = [], [], []

    def vtx(i):
        if i not in vid:
            vid[i] = len(Vd)
            Vd.append(D[i]); Vr.append(r[i]); Vsrc.append((i, i, 0.0))
        return vid[i]

    def evtx(i, j):
        a, b = (i, j) if i < j else (j, i)
        key = (a, b)
        if key not in vid:
            t = float(np.clip(e[a] / (e[a] - e[b]), 0.03, 0.97))
            d = (1 - t) * D[a] + t * D[b]
            d = d / np.linalg.norm(d)
            vid[key] = len(Vd)
            Vd.append(d); Vr.append((1 - t) * r[a] + t * r[b]); Vsrc.append((a, b, t))
        return vid[key]

    tris = []
    for f in F:
        ins = pos[f]
        k = int(ins.sum())
        if k == 3:
            tris.append((vtx(f[0]), vtx(f[1]), vtx(f[2])))
        elif k == 1:
            i = int(np.argmax(ins))
            a, b, c_ = f[i], f[(i + 1) % 3], f[(i + 2) % 3]
            tris.append((vtx(a), evtx(a, b), evtx(a, c_)))
        elif k == 2:
            i = int(np.argmin(ins))
            o, b, c_ = f[i], f[(i + 1) % 3], f[(i + 2) % 3]
            pb, pc = evtx(b, o), evtx(c_, o)
            tris.append((vtx(b), vtx(c_), pc))
            tris.append((vtx(b), pc, pb))
    return np.array(Vd), np.array(Vr), np.array(Vsrc, dtype=object), np.array(tris, int).reshape(-1, 3)


def _components(nv, T):
    parent = np.arange(nv)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for f in T:
        ra, rb, rc_ = find(f[0]), find(f[1]), find(f[2])
        parent[rb] = ra
        parent[find(rc_)] = ra
    return np.array([find(f[0]) for f in T])


# ----------------------------------------------------------------------------- cards vs shell
CARD_LIFT = 0.0006             # m: card vertices under the shell are lifted this far above it
# r8 (2026-12-01): the cards the photo camera does not see read as black scratches over the shell from behind (their
# tone is the front's, near-black, under a shell that is brighter there). They take a lighter, warmer, per-clump varied tone
# the more the photo camera sees them edge-on or from behind.
# r8: the shell's inner side the photo camera sees over the photo's skin / background is transparent there (the photo's
# matte): the same texels from behind are a hole in the back hair (skin showing). Single-sided (outward) faces of KM_HairCap
# (an existing object, whose material is single-sided: the photo camera, seeing the inner side, culls them) cover them.
COVER_HOLES = True
SHEET_LOCKS = True
COVER_OFFSET = -0.0008         # m: the cover lies this far INSIDE the shell (only seen where the shell is transparent)
COVER_MIN_SHARE = 0.2          # share of a face's sample points on such texels
BACK_TONE = True
BACK_TONE_FACING = (0.40, 0.05)    # cos (card normal . to the photo camera): the weight is 0 above the first, 1 below the second
BACK_TONE_GAIN = (1.7, 2.9)        # per-clump gain range (x HairTone; the byte colour saturates at 1)
BACK_TONE_PLANE = (0.010, -0.025)  # m behind the head's middle plane (x toward the photo camera): the weight rises over this range
BACK_TONE_WARM = 0.10              # per-clump warm / cool shift (R x (1+w), B x (1-w))

CARD_IN_ERODE = 6              # px: the photo hair interior (cards seen over it go)
CROWN_FREE = 0.065             # m: no card shows within this of the crown whorl (the shell carries the crown: cards
#                                lying flat on it read as black strips from above)
TOP_NZ = 0.50                  # no card where the shell's normal points up more than this (the top of the head)
FLY_U = 0.75                   # hair.py's atlas: the 'fine' (flyaway) strips start at this u (those cards go)
CARD_STANDOFF = (0.0012, 0.12)  # cards the photo camera does not see: standoff over the shell beyond the first (m) is
#                                scaled by the second (strands hovering 3-10 mm off the shell's outline enclosed the
#                                background between them from +-30..60 deg: see-through slivers on the back of the head)
CARD_STANDOFF_EAR = (0.0025, 0.35)  # ... and the cards the photo camera sees near the ears, below their tops (their
#                                strands hovering off the curtain's outline broke into dashes up close; gentler: they
#                                draw the outline's breakup at the photo framing)
CARD_BAD_SHARE = 0.35          # a card goes when this share of its camera-seen footprint is over the
#                                photo's hair interior, over skin, or past the photo's outline


def _card_components(me):
    nv = len(me.vertices)
    parent = np.arange(nv)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for p in me.polygons:
        vs = p.vertices
        r0 = find(vs[0])
        for v in vs[1:]:
            parent[find(v)] = r0
    return np.array([find(i) for i in range(nv)])


def back_tone_cards(me, X, nrm, comp_inv, c):
    """Lighter, warmer, per-clump varied HairTone on the cards the photo camera sees edge-on or from behind (BACK_TONE)."""
    ca = me.color_attributes.get('HairTone')
    if ca is None:
        return 0
    nv = len(me.vertices)
    view = C.CAM_CHAR - X
    view /= np.maximum(np.linalg.norm(view, axis=1, keepdims=True), 1e-9)
    nn = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
    fa = np.sum(nn * view, 1)
    w = C.smoothstep(BACK_TONE_FACING[0], BACK_TONE_FACING[1], fa)
    cam_dir = (C.CAM_CHAR - c) / np.linalg.norm(C.CAM_CHAR - c)
    w = w * C.smoothstep(BACK_TONE_PLANE[0], BACK_TONE_PLANE[1], np.sum((X - c) * cam_dir, 1))     # (behind the head's middle only)
    ncomp = int(comp_inv.max()) + 1
    rng = np.random.default_rng(8801)
    g = np.exp(rng.uniform(np.log(BACK_TONE_GAIN[0]), np.log(BACK_TONE_GAIN[1]), ncomp))[comp_inv]
    warm = rng.uniform(-1.0, 1.0, ncomp)[comp_inv] * BACK_TONE_WARM
    buf = np.empty(nv * 4, np.float32)
    ca.data.foreach_get('color', buf)
    rgba = buf.reshape(-1, 4).copy()
    k = 1.0 + w * (g - 1.0)
    rgba[:, 0] *= k * (1.0 + w * warm)
    rgba[:, 1] *= k
    rgba[:, 2] *= k * (1.0 - w * warm)
    rgba[:, :3] = np.clip(rgba[:, :3], 0.0, 1.0)
    ca.data.foreach_set('color', rgba.astype(np.float32).ravel())
    return int((w > 0.5).sum())


def fit_cards_to_shell(cards, c, shell_bvh, src, crown=None, ear_kd=None):
    """Lift the card vertices that lie under the shell onto it (+CARD_LIFT) so no card pierces it,
    remove the cards entirely under it, then remove the cards the photo camera sees over the photo's
    hair interior, over skin, or past the photo's outline (the shell shows the photo's own hair
    there; the cards along the outline, the sides and the back stay). Keeps custom normals, UVs,
    colours and weights. Returns stats."""
    import bmesh
    from mathutils import Vector
    me = cards.data
    nv = len(me.vertices)
    co = np.empty(nv * 3, np.float32)
    me.vertices.foreach_get('co', co)
    M = np.asarray(cards.matrix_world, float)
    Minv = np.linalg.inv(M)
    X = co.reshape(-1, 3).astype(np.float64) @ M[:3, :3].T + M[:3, 3]
    nl = len(me.loops)
    lv = np.empty(nl, np.int32)
    me.loops.foreach_get('vertex_index', lv)
    ln = np.empty(nl * 3, np.float32)
    me.corner_normals.foreach_get('vector', ln)
    vnorm = np.zeros((nv, 3))
    vnorm[lv] = ln.reshape(-1, 3)
    comp = _card_components(me)
    ids, inv = np.unique(comp, return_inverse=True)
    # radial depth under the shell (ray from the star centre through the vertex)
    rad = X - c
    rr = np.linalg.norm(rad, axis=1)
    dirs = rad / rr[:, None]
    t_hit = np.full(nv, np.nan)
    for i in range(nv):
        h = shell_bvh.ray_cast(Vector(c), Vector(dirs[i]), 0.4)
        if h[0] is not None:
            t_hit[i] = h[3]
    out = ~np.isfinite(t_hit) | (rr >= t_hit + 0.0003)
    # on the top of the head (where the shell faces up) the cards lie flat on it: from above they read as flat,
    # hard-edged black strips, so the shell carries the top as it carries the crown
    top_nz = np.zeros(nv)
    for i in np.nonzero(out)[0]:
        h = shell_bvh.find_nearest(Vector(X[i]), 0.05)
        if h[0] is not None:
            top_nz[i] = h[1][2]
    # every card is a ribbon: vertices (2 per station, root -> tip) are consecutive (hair.build_cards).
    # Stations under the shell go, except the one next to a station outside it, which is lifted onto
    # the shell: a card emerges from the shell instead of piercing it, and nothing hides under it
    keep_v = np.zeros(nv, bool)
    land_a, land_b = [], []
    order = np.argsort(inv, kind='stable')
    bounds = np.concatenate([[0], np.cumsum(np.bincount(inv))])
    for ci in range(len(ids)):
        vs = order[bounds[ci]:bounds[ci + 1]]
        vs = np.sort(vs)
        ns = len(vs) // 2
        if ns * 2 != len(vs):
            keep_v[vs] = True                      # not a ribbon: leave it alone
            continue
        so = out[vs[0::2]] | out[vs[1::2]]
        # what shows of a card near the crown whorl (strands rise steeply there) or a stub of one or
        # two segments reads as a loose polygon on the shell: the shell carries those
        if crown is not None:
            so &= np.linalg.norm(0.5 * (X[vs[0::2]] + X[vs[1::2]]) - crown, axis=1) > CROWN_FREE
        so &= np.maximum(top_nz[vs[0::2]], top_nz[vs[1::2]]) < TOP_NZ
        if so.sum() < 3:
            continue
        ks = so.copy()
        ks[1:] |= so[:-1]
        ks[:-1] |= so[1:]
        keep_v[vs[0::2][ks]] = True
        keep_v[vs[1::2][ks]] = True
        land = ks & ~so                            # the station where the card meets the shell
        land_a.append(vs[0::2][land])
        land_b.append(vs[1::2][land])
    gone_deep = ~keep_v
    lift = keep_v & ~out
    X2 = X.copy()
    # where a card meets the shell it narrows to a point (no hard-cut root on the shell's surface)
    if land_a:
        la, lb = np.concatenate(land_a).astype(int), np.concatenate(land_b).astype(int)
        mid = 0.5 * (X[la] + X[lb])
        X2[la] = mid
        X2[lb] = mid
        rad2 = X2 - c
        rr = np.linalg.norm(rad2, axis=1)
        dirs = rad2 / rr[:, None]
        for i in np.concatenate([la, lb]):
            h = shell_bvh.ray_cast(Vector(c), Vector(dirs[i]), 0.4)
            t_hit[i] = h[3] if h[0] is not None else np.nan
        lift &= np.isfinite(t_hit)
    X2[lift] = c + dirs[lift] * (t_hit[lift] + CARD_LIFT)[:, None]
    quads = np.array([list(p.vertices) for p in me.polygons if len(p.vertices) == 4], int)
    quads = quads[keep_v[quads].all(1)]
    # a quad whose corners clear the shell can still dip into it between them (the shell curves):
    # push such quads out by their deepest point
    st_ = np.array([(s_, t_) for s_ in (0.2, 0.5, 0.8) for t_ in (0.2, 0.5, 0.8)])

    def push_out_dips(X2):
        for _ in range(3):
            Pq = ((1 - st_[None, :, 0, None]) * (1 - st_[None, :, 1, None]) * X2[quads[:, 0]][:, None]
                  + st_[None, :, 0, None] * (1 - st_[None, :, 1, None]) * X2[quads[:, 1]][:, None]
                  + st_[None, :, 0, None] * st_[None, :, 1, None] * X2[quads[:, 2]][:, None]
                  + (1 - st_[None, :, 0, None]) * st_[None, :, 1, None] * X2[quads[:, 3]][:, None])   # (Q, 9, 3)
            rq = np.linalg.norm(Pq - c, axis=2)
            dq = (Pq - c) / rq[..., None]
            deficit = np.zeros(len(quads))
            flat_d = dq.reshape(-1, 3)
            flat_r = rq.ravel()
            th = np.full(len(flat_d), np.nan)
            for i in range(len(flat_d)):
                h = shell_bvh.ray_cast(Vector(c), Vector(flat_d[i]), 0.4)
                if h[0] is not None:
                    th[i] = h[3]
            under_q = np.where(np.isfinite(th), th + 0.0003 - flat_r, 0.0).reshape(len(quads), -1)
            deficit = np.maximum(under_q.max(1), 0.0)
            bad = deficit > 0.0
            if not bad.any():
                break
            push = np.zeros(nv)
            for k in range(4):
                np.maximum.at(push, quads[bad, k], deficit[bad])
            rad2 = X2 - c
            rn = np.linalg.norm(rad2, axis=1)
            X2 = np.where((push > 0)[:, None], c + rad2 / rn[:, None] * (rn + push)[:, None], X2)
        return X2
    X2 = push_out_dips(X2)
    # what the photo camera sees of each card (samples across every quad), z-buffered against the
    # head, hood and shell
    samples, owner = [], []
    for s_ in (0.17, 0.5, 0.83):
        for t_ in (0.17, 0.5, 0.83):
            Pq = ((1 - s_) * (1 - t_) * X2[quads[:, 0]] + s_ * (1 - t_) * X2[quads[:, 1]]
                  + s_ * t_ * X2[quads[:, 2]] + (1 - s_) * t_ * X2[quads[:, 3]])
            samples.append(Pq)
            owner.append(quads[:, 0])
    Ps = np.vstack(samples)
    own = inv[np.concatenate(owner)]
    uv, dep = C.project(Ps)
    zb = src['zb_all']
    inside = (uv[:, 0] >= 1) & (uv[:, 0] < C.IMG_W - 1) & (uv[:, 1] >= 1) & (uv[:, 1] < C.IMG_H - 1)
    ui = np.clip(uv[:, 0].astype(int), 0, C.IMG_W - 1)
    vi = np.clip(uv[:, 1].astype(int), 0, C.IMG_H - 1)
    seen = inside & (dep <= zb[vi, ui] + CARD_LIFT + 0.0004) & (uv[:, 1] < 960)
    hair = src['hair']
    interior = _erode(hair, CARD_IN_ERODE)[vi, ui]
    over_skin = src['skinish'][vi, ui] & ~hair[vi, ui]
    past = ~_dilate(hair, 3)[vi, ui] & ~src['skinish'][vi, ui]
    bad = seen & (interior | over_skin | past)
    n_seen = np.bincount(own, weights=seen.astype(float), minlength=len(ids))
    n_bad = np.bincount(own, weights=bad.astype(float), minlength=len(ids))
    drop_c = (n_bad > CARD_BAD_SHARE * np.maximum(n_seen, 1.0)) & (n_seen >= 2)
    # above the crown a card the camera sees against the sky, off the shell, floats detached (the shell's
    # outline is the crown's there)
    afloat = seen & ~np.isfinite(zb[vi, ui]) & (uv[:, 1] < CROWN_ROWS[1])
    n_float = np.bincount(own, weights=afloat.astype(float), minlength=len(ids))
    drop_c |= n_float > CARD_BAD_SHARE * np.maximum(n_seen, 1.0)
    # the flyaways (hair.py's thin strands rising off the top: the atlas's 'fine' strips, u >= FLY_U) go: past
    # the shell's outline they are the cards the photo camera sees beside its crown, and the few the rule
    # above left (too little of them seen) floated detached above it; under three.js's alpha test their
    # 1-2 mm strips break into dashes
    luv = np.empty(len(me.loops) * 2, np.float32)
    me.uv_layers.active.data.foreach_get('uv', luv)
    u_v = np.zeros(nv)
    u_v[lv] = luv.reshape(-1, 2)[:, 0]
    fly_c = np.bincount(inv, weights=(u_v >= FLY_U).astype(float), minlength=len(ids)) > 0.5 * np.bincount(inv, minlength=len(ids))
    drop_c |= fly_c
    drop_v = drop_c[inv] | gone_deep
    # the cards the photo camera never sees lie closer on the shell (CARD_STANDOFF)
    n_vis = np.bincount(own, weights=(inside & (dep <= zb[vi, ui] + 0.002)).astype(float), minlength=len(ids))
    unseen_c = (n_vis == 0)[inv] & ~drop_v
    s0 = np.where(unseen_c, CARD_STANDOFF[0], np.inf)
    s1 = np.full(nv, CARD_STANDOFF[1])
    # (and within the ear hem's zone the cards the photo camera sees too, gentler: along the curtain's outline behind
    # the ears their strands hovered off the shell and broke into dashes up close)
    if ear_kd is not None:
        kd_, z_top_ = ear_kd
        near_ = [kd_.find(p) for p in X2]
        near_ear_v = ((np.array([h[2] for h in near_]) < EAR_HEM_R[0])
                      & (X2[:, 2] < np.array([z_top_[h[1]] for h in near_])) & ~unseen_c & ~drop_v)
        s0 = np.where(near_ear_v, CARD_STANDOFF_EAR[0], s0)
        s1 = np.where(near_ear_v, CARD_STANDOFF_EAR[1], s1)
        unseen_c |= near_ear_v
    n_comp = 0
    if unseen_c.any():
        rad2 = X2 - c
        rn = np.linalg.norm(rad2, axis=1)
        dn = rad2 / rn[:, None]
        t_s = np.full(nv, np.nan)
        for i in np.nonzero(unseen_c)[0]:
            h = shell_bvh.ray_cast(Vector(c), Vector(dn[i]), 0.4)
            if h[0] is not None:
                t_s[i] = h[3]
        so_ = rn - t_s
        comp_ = unseen_c & np.isfinite(t_s) & (so_ > s0)
        rn_new = t_s + s0 + (so_ - s0) * s1
        X2 = np.where(comp_[:, None], c + dn * np.where(comp_, rn_new, rn)[:, None], X2)
        n_comp = int(comp_.sum())
        X2 = push_out_dips(X2)                     # (the closer quads must not dip into the shell either)
    gone_c = np.bincount(inv, weights=(~gone_deep).astype(float), minlength=len(ids)) == 0
    n_under = int(len(ids) - np.unique(inv[keep_v]).size)
    log(f'cards: {n_under} entirely under the shell removed, {int(gone_deep.sum())} vertices under it dropped, '
        f'{int(lift.sum())} lifted onto it; seen by the photo camera over its hair interior / skin / past its outline: '
        f'{int(drop_c.sum())} removed (of {int((n_seen >= 2).sum())} seen; flyaways among them {int((fly_c & ~gone_c).sum())}); '
        f'{n_comp} vertices of unseen cards brought closer to the shell')
    if BACK_TONE:
        n_bt = back_tone_cards(me, X2, vnorm, inv, c)
        log(f'cards: {n_bt} vertices of the cards the photo camera does not see take the lighter back tone')
    # write the lifted positions, then delete
    local = X2 @ Minv[:3, :3].T + Minv[:3, 3]
    me.vertices.foreach_set('co', local.astype(np.float32).ravel())
    me.update()
    keep_idx = np.where(~drop_v)[0]
    if drop_v.any():
        bm = bmesh.new()
        bm.from_mesh(me)
        bm.verts.ensure_lookup_table()
        bmesh.ops.delete(bm, geom=[bm.verts[i] for i in np.where(drop_v)[0]], context='VERTS')
        bm.to_mesh(me)
        bm.free()
        me.update()
    # bmesh keeps the survivors in order: restore their normals
    if len(me.vertices) == len(keep_idx):
        me.normals_split_custom_set_from_vertices([tuple(n) for n in vnorm[keep_idx]])
    else:
        C.degraded('hair_shell', f'card cull: vertex count {len(me.vertices)} != expected {len(keep_idx)}; the '
                   'cards\' custom normals were not restored')
    return dict(cards_removed_under=n_under, cards_removed_front=int(drop_c.sum()),
                verts_lifted=int(lift.sum()), card_faces_left=len(me.polygons), verts_closer=n_comp)


# ----------------------------------------------------------------------------- patches
CLEAR_EAR = 0.0015             # m: the hair over the ear tops lies this far out of the ear's surface ...
CLEAR_EAR_MIN = 0.0010         # ... and never closer (vertices and face centres, after the decimation)
EAR_PATCH_LOW = 0.30           # the ear-top patch never reaches below this fraction of the ear's height
EAR_PATCH_PX = 9.0             # ... nor further than this past the photo's hair edge (its matte cuts it there)
EAR_PATCH_TRIS = 1600          # its triangles (decimated from KM_Head's dense ears)
EAR_PATCH_MEDIAL = -0.6        # ear faces whose normal points this far toward the skull (x) are left out
PATCH_TEXELS_PX = 2.5          # patch texels per photo px (at most)
PATCH_REGIONS = ((0.005, 0.735, 0.365, 0.995), (0.635, 0.735, 0.995, 0.995))   # atlas corners: front, back
# m: least distance between the shell's faces (and the cap's faces moved into it) and the hood / tee, face to point
# both ways (off_hood). The vertex clearance HOOD_GAP never sees the hood's rim behind the neck reaching toward the
# middle of the long faces along the shell's lower edge behind Kyle's right ear: 1.55 mm at rest, 0.33 mm at a sigh
# after the round-2 merge refitted the hood to the wider neck. The rim is chest-weighted, the hair there
# neck-weighted (shell_neck_share), and the largest sigh (breath 1.84: chest extension and expansion, bust lift)
# brings it ~1.2 mm closer: 3.4 mm at rest keeps >= 2 mm in every idle pose (2.14 mm at a sigh with the head turned)
PATCH_HOOD_GAP = 0.0034
CAP_CROSS_DROP = True          # KM_HairCap faces through the shell go (cap_faces_crossing)


def _closest_on_tri(p, a, b, c):
    """Closest point on triangle (a, b, c) to p and its barycentric weights (Ericson)."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = ab @ ap, ac @ ap
    if d1 <= 0 and d2 <= 0:
        return a, np.array([1.0, 0.0, 0.0])
    bp = p - b
    d3, d4 = ab @ bp, ac @ bp
    if d3 >= 0 and d4 <= d3:
        return b, np.array([0.0, 1.0, 0.0])
    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        v = d1 / (d1 - d3)
        return a + v * ab, np.array([1.0 - v, v, 0.0])
    cp = p - c
    d5, d6 = ab @ cp, ac @ cp
    if d6 >= 0 and d5 <= d6:
        return c, np.array([0.0, 0.0, 1.0])
    vb = d5 * d2 - d1 * d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        w = d2 / (d2 - d6)
        return a + w * ac, np.array([1.0 - w, 0.0, w])
    va = d3 * d6 - d5 * d4
    if va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return b + w * (c - b), np.array([0.0, 1.0 - w, w])
    den = 1.0 / (va + vb + vc)
    v, w = vb * den, vc * den
    return a + ab * v + ac * w, np.array([1.0 - v - w, v, w])


def off_hood(Vp, Fp, bvh_hood, Xhood, gap=PATCH_HOOD_GAP, iters=8, max_move=0.0025):
    """Keep a mesh's faces `gap` clear of the hood / tee: the hood's vertices against the faces (the hood's rim behind
    the neck came closest to the middle of long boundary faces, which the vertex clearance (HOOD_GAP) never sees) and
    the faces' vertices against the hood's surface. The corners of a face that is too close move away from the hood
    along the separation from its closest point (the corner nearest the contact the most, at most max_move in all);
    everything else stays. Returns (moved V, largest move in m, closest gap before in m, vertices moved)."""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    V = np.array(Vp, float)
    V0 = V.copy()
    F = np.asarray(Fp, int)
    lo, hi = V.min(0) - gap - 0.005, V.max(0) + gap + 0.005
    H = Xhood[np.all((Xhood > lo) & (Xhood < hi), 1)]
    before = np.inf
    for it in range(iters):
        bvh_s = BVHTree.FromPolygons([tuple(p) for p in V], [tuple(int(i) for i in f) for f in F])
        push = np.zeros_like(V)
        worst = np.inf
        for h in H:
            loc, _, fi, d = bvh_s.find_nearest(Vector(h), gap)
            if loc is None:
                continue
            worst = min(worst, d)
            if d < 1e-9:
                continue
            q = np.array(loc)
            f = F[fi]
            _, w = _closest_on_tri(q, V[f[0]], V[f[1]], V[f[2]])
            s = (q - h) / d
            for k in range(3):
                p = s * (gap - d) * (w[k] / max(float(w.max()), 1e-9))
                if p @ p > push[f[k]] @ push[f[k]]:
                    push[f[k]] = p
        for i in np.unique(F):
            hit = bvh_hood.find_nearest(Vector(V[i]), gap)
            if hit[0] is None:
                continue
            worst = min(worst, hit[3])
            sv = V[i] - np.array(hit[0])
            dn = float(np.linalg.norm(sv))
            s = sv / dn if dn > 1e-9 else np.array(hit[1])
            p = s * (gap - hit[3])
            if p @ p > push[i] @ push[i]:
                push[i] = p
        if it == 0:
            before = worst
        if not np.any(push):
            break
        V = V + 1.05 * push
        mv = V - V0
        ln = np.linalg.norm(mv, axis=1)
        over = ln > max_move
        V[over] = V0[over] + mv[over] * (max_move / ln[over])[:, None]
    moved = np.linalg.norm(V - V0, axis=1)
    return V, float(moved.max()), float(before), int((moved > 1e-6).sum())


def _mesh_world_poly(ob):
    """Like _mesh_world, plus the polygon index of each triangle."""
    import bpy
    dg = bpy.context.evaluated_depsgraph_get()
    oe = ob.evaluated_get(dg)
    me = oe.to_mesh()
    me.calc_loop_triangles()
    n = len(me.vertices)
    co = np.empty(n * 3, np.float32)
    me.vertices.foreach_get('co', co)
    nt = len(me.loop_triangles)
    tri = np.empty(nt * 3, np.int32)
    me.loop_triangles.foreach_get('vertices', tri)
    tp = np.empty(nt, np.int32)
    me.loop_triangles.foreach_get('polygon_index', tp)
    pverts = [list(p.vertices) for p in me.polygons]
    oe.to_mesh_clear()
    M = np.asarray(ob.matrix_world, float)
    X = co.reshape(-1, 3).astype(np.float64) @ M[:3, :3].T + M[:3, 3]
    return X, tri.reshape(-1, 3), tp, pverts


def _px_lookup(P):
    uv, dep = C.project(P)
    ins = (uv[:, 0] >= 1) & (uv[:, 0] < C.IMG_W - 1) & (uv[:, 1] >= 1) & (uv[:, 1] < C.IMG_H - 1)
    ui = np.clip(uv[:, 0].astype(int), 0, C.IMG_W - 1)
    vi = np.clip(uv[:, 1].astype(int), 0, C.IMG_H - 1)
    return uv, dep, ins, ui, vi


def cap_faces_crossing(cap, V, F):
    """Polygons of KM_HairCap with an edge (its triangulation's diagonals included: the GLB is triangulated) through the
    shell (its patches included). At rest they poke out of it behind Kyle's right ear and beside his left temple,
    hidden; with the head turned to the look clamp and nodding up the photo camera saw them as flat dark shards beside
    the shell's edge (yaw +12, pitch -8: 156 px). Hiding the cap showed the shell or its inner side behind every one of
    those pixels (no see-through). The cap seen past the shell's edge without crossing it stays (yaw -12: ~60-90 px, as
    in round 2). Returns polygon indices."""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    X, T, Tp, _ = _mesh_world_poly(cap)
    bvh = BVHTree.FromPolygons([tuple(p) for p in V], [tuple(int(i) for i in f) for f in F])
    eps = 1e-5
    bad = set()
    for t, tri in enumerate(T):
        if int(Tp[t]) in bad:
            continue
        for k in range(3):
            a, b = X[tri[k]], X[tri[(k + 1) % 3]]
            ln = float(np.linalg.norm(b - a))
            if ln < 4 * eps:
                continue
            d = (b - a) / ln
            # (not at the edge's own ends: the faces moved into the shell share the cap's vertices)
            if bvh.ray_cast(Vector(a + d * eps), Vector(d), ln - 2 * eps)[0] is not None:
                bad.add(int(Tp[t]))
                break
    return np.array(sorted(bad), int)


def cap_patch(cap, zb_main, src, drop_zone=None):
    """KM_HairCap's faces the photo camera sees in front of everything else where the photo shows hair (the
    gap between a curtain and the jaw), grown by a ring of faces. Returns (V, F, cap polygon indices, cap
    vertex index of each V, cap polygon indices dropped): drop_zone(points) > 0.5 at a face's centre drops it (it
    leaves the cap and does not move into the shell)."""
    X, T, Tp, pverts = _mesh_world_poly(cap)
    tri = X[T]
    cen = tri.mean(1)
    seen = np.zeros(len(T), bool)
    for P in [cen] + [0.5 * (cen + tri[:, k]) for k in range(3)]:
        uv, dep, ins, ui, vi = _px_lookup(P)
        s = C.sample_bilinear(src['sdf'][..., None], uv)[:, 0]
        seen |= ins & (dep <= zb_main[vi, ui] - 0.0005) & (s > -MARGIN_PX)
    polys = np.unique(Tp[seen])
    if len(polys) == 0:
        return None
    vin = np.zeros(len(X), bool)
    for p in polys:
        vin[pverts[p]] = True
    polys = np.array([i for i, pv in enumerate(pverts) if vin[pv].any()], int)
    if drop_zone is not None:
        # (in the zone behind and below Kyle's right ear the cap's faces showed as thin shards seen edge-on: they go
        # from the cap and are not moved into the shell, RIGHT_NAPE)
        pc_ = np.array([X[pverts[p]].mean(0) for p in polys]) if len(polys) else np.zeros((0, 3))
        gone = drop_zone(pc_) > 0.5 if len(polys) else np.zeros(0, bool)
        dropped = polys[gone]
        polys = polys[~gone]
    else:
        dropped = np.zeros(0, int)
    if len(polys) == 0:
        return None if len(dropped) == 0 else (np.zeros((0, 3)), np.zeros((0, 3), int), np.zeros(0, int),
                                               np.zeros(0, int), dropped)
    sel = np.isin(Tp, polys)
    Ts = T[sel]
    used = np.unique(Ts)
    remap = np.full(len(X), -1)
    remap[used] = np.arange(len(used))
    return X[used], remap[Ts], polys, used, dropped


def ear_back_curtain(Xh, Th, rng_, src, c, shell_px=None):
    """The hair hanging behind Kyle's right ear as the photo shows it (EAR_BACK): a grid over the photo's hair between
    its outline and the ear's outer rim, below the lobe over to the jaw and the neck (EAR_BACK_ROWS), each vertex where
    its photo ray meets the plane EAR_BACK_GAP behind the ear's rearmost vertex (character frame: +y is back), none
    within EAR_BACK_CLEAR of the head; faces turned to the photo camera. Returns (V, F, the plane's y) or None."""
    e = C.landmarks()['ear_R']
    rim = np.array(e['outer'], float)
    rim = rim[np.argsort(rim[:, 1])]
    Pe = None
    for a_, b_, *rest in (rng_ or []):
        P_ = Xh[int(a_):int(b_)]
        if len(P_) and P_[:, 0].mean() < c[0]:            # Kyle's right (-x)
            Pe = P_
    if Pe is None:
        return None
    y0 = float(Pe[:, 1].max()) + EAR_BACK_GAP
    hair = _dilate(src['hair'], EAR_BACK_OUT_PX)
    H_, W_ = hair.shape
    ys = np.arange(EAR_BACK_ROWS[0], EAR_BACK_ROWS[1] + 1e-6, EAR_BACK_STEP)
    xs = np.arange(rim[:, 0].min() - 90.0, rim[:, 0].max() + EAR_BACK_UNDER_PX + 1e-6, EAR_BACK_STEP)
    X, Y = np.meshgrid(xs, ys)
    x_rim = np.interp(Y, rim[:, 1], rim[:, 0]) + EAR_BACK_RIM_PX       # (held past the rim's ends)
    # below the lobe the curtain reaches over to the jaw and the neck: the photo's hair decides there (no vertical edge
    # where the sheet would stop under the lobe)
    x_rim = np.where(Y > rim[:, 1].max() + EAR_BACK_LOBE_PX, np.inf, x_rim)
    ins = hair[np.clip(Y.astype(int), 0, H_ - 1), np.clip(X.astype(int), 0, W_ - 1)] & (X <= x_rim)
    if shell_px is not None and len(shell_px):
        # under the front layer: inside the main shell's outline (no hook past it at the ear's top)
        left = shell_px[(shell_px[:, 0] < rim[:, 0].max()) & (shell_px[:, 1] > EAR_BACK_ROWS[0] - 6.0)
                        & (shell_px[:, 1] < EAR_BACK_TOP_ROW + 6.0)]
        for j, yy in enumerate(ys):
            if yy > EAR_BACK_TOP_ROW:
                break
            near_ = left[np.abs(left[:, 1] - yy) < 2.5]
            if len(near_):
                ins[j] &= X[j] >= near_[:, 0].min() + EAR_BACK_INSET_PX
    ins = ins.ravel()
    uv = np.stack([X.ravel(), Y.ravel()], -1)
    d = C.pixel_ray(uv)
    V = C.CAM_CHAR + d * ((y0 - C.CAM_CHAR[1]) / d[:, 1])[:, None]
    ny, nx = X.shape
    F = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a = j * nx + i
            q = (a, a + 1, a + nx, a + nx + 1)
            # (each triangle on its own, with the quad split toward the inside: the outline steps diagonally, no
            # 3-px stair steps)
            if all(ins[k] for k in q):
                F += [(q[0], q[2], q[1]), (q[1], q[2], q[3])]
            else:
                for t in ((q[0], q[2], q[1]), (q[1], q[2], q[3]), (q[0], q[3], q[1]), (q[0], q[2], q[3])):
                    if all(ins[k] for k in t):
                        F.append(t)
                        break
    if len(F) < 20:
        return None
    F = np.array(F, int)
    # never closer than EAR_BACK_CLEAR to the head (ears included): those vertices' faces go
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    bvh = BVHTree.FromPolygons([tuple(q) for q in Xh], [tuple(int(i) for i in t) for t in Th])
    near = np.zeros(len(V), bool)
    for i in np.unique(F):
        hit = bvh.find_nearest(Vector(V[i]), EAR_BACK_CLEAR)
        near[i] = hit[0] is not None
    if near.any():
        F = F[~near[F].any(1)]
        log(f'ear back curtain: {int(near.sum())} vertices within {1000 * EAR_BACK_CLEAR:.1f} mm of the head: their faces dropped')
    if len(F) < 20:
        return None
    used = np.unique(F)
    remap = np.full(len(V), -1)
    remap[used] = np.arange(len(used))
    V, F = V[used], remap[F]
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    flip = np.sum(fn * (C.CAM_CHAR - V[F].mean(1)), 1) < 0
    F[flip] = F[flip][:, ::-1]
    log(f'ear back curtain: {len(V)} verts, {len(F)} tris, plane {1000 * (y0 - c[1]):.1f} mm behind the star centre')
    return V, F, y0


def ear_patch(Xh, Th, rng_, src):
    """The hair over the ear tops: KM_Head's ear triangles whose photo pixel is the photo's hair (down to
    MARGIN_PX past its edge; never the lower ear), CLEAR_EAR out along the ear's normals. Returns (V, F)."""
    if not rng_:
        return None
    ear_v = np.zeros(len(Xh), bool)
    low_ok = np.zeros(len(Xh), bool)
    for a, b, *_ in rng_:
        a, b = int(a), int(b)
        ear_v[a:b] = True
        zz = Xh[a:b, 2]
        z_top, z_bot = np.percentile(zz, 98), np.percentile(zz, 2)
        low_ok[a:b] = zz > z_bot + EAR_PATCH_LOW * (z_top - z_bot)
    et = Th[ear_v[Th].all(1)]
    if not len(et):
        return None
    fn = np.cross(Xh[et[:, 1]] - Xh[et[:, 0]], Xh[et[:, 2]] - Xh[et[:, 0]])
    vn = np.zeros_like(Xh)
    for k in range(3):
        np.add.at(vn, et[:, k], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
    cen = Xh[et].mean(1)
    uv, _, ins, _, _ = _px_lookup(cen)
    s = C.sample_bilinear(src['sdf_strict'][..., None], uv)[:, 0]
    # (the ear's lateral side and rim only: offset along the normals of its medial side, which faces the
    # skull a few mm away, it would reach into the head)
    fu = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    lateral = np.sign(cen[:, 0] - np.median(Xh[:, 0]))
    keep = ins & (s > -EAR_PATCH_PX) & low_ok[et].all(1) & (fu[:, 0] * lateral > EAR_PATCH_MEDIAL)
    if keep.sum() < 10:
        return None
    Ts = et[keep]
    used = np.unique(Ts)
    remap = np.full(len(Xh), -1)
    remap[used] = np.arange(len(used))
    Vp, Fp = _decimate(Xh[used] + vn[used] * CLEAR_EAR, remap[Ts], EAR_PATCH_TRIS)
    # the decimation moves vertices off the offset surface: keep every vertex and face centre at least
    # CLEAR_EAR_MIN out of the ear (it moves with it: no ear poking through)
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    bvh = BVHTree.FromPolygons([tuple(p) for p in Xh], [tuple(int(i) for i in t) for t in Th])
    for _ in range(3):
        moved = 0
        pts = np.vstack([Vp, Vp[Fp].mean(1)])
        owner = np.concatenate([np.arange(len(Vp)), -1 - np.arange(len(Fp))])
        push = np.zeros(len(Vp))
        pdir = np.zeros((len(Vp), 3))
        for p, o in zip(pts, owner):
            loc, nrm, _, dist = bvh.find_nearest(Vector(p), 0.01)
            if loc is None:
                continue
            nrm = np.array(nrm)
            sd = float(np.dot(p - np.array(loc), nrm))
            if sd < CLEAR_EAR_MIN:
                need = CLEAR_EAR - sd
                for vi_ in ([o] if o >= 0 else list(Fp[-1 - o])):
                    if need > push[vi_]:
                        push[vi_] = need
                        pdir[vi_] = nrm
        hit = push > 0
        if not hit.any():
            break
        Vp[hit] += pdir[hit] * push[hit, None]
        moved += int(hit.sum())
    return Vp, Fp


def _decimate(V, F, target):
    """Collapse-decimate a triangle mesh to about `target` triangles (Blender's Decimate modifier)."""
    if len(F) <= target:
        return V, F
    import bpy
    me = bpy.data.meshes.new('km_tmp_decimate')
    me.from_pydata([tuple(p) for p in V], [], [tuple(int(i) for i in f) for f in F])
    ob = bpy.data.objects.new('km_tmp_decimate', me)
    bpy.context.scene.collection.objects.link(ob)
    mod = ob.modifiers.new('dec', 'DECIMATE')
    mod.ratio = float(target) / len(F)
    mod.use_collapse_triangulate = True
    dg = bpy.context.evaluated_depsgraph_get()
    oe = ob.evaluated_get(dg)
    m2 = oe.to_mesh()
    m2.calc_loop_triangles()
    co = np.empty(len(m2.vertices) * 3, np.float32)
    m2.vertices.foreach_get('co', co)
    tri = np.empty(len(m2.loop_triangles) * 3, np.int32)
    m2.loop_triangles.foreach_get('vertices', tri)
    oe.to_mesh_clear()
    bpy.data.objects.remove(ob, do_unlink=True)
    bpy.data.meshes.remove(me)
    return co.reshape(-1, 3).astype(np.float64), tri.reshape(-1, 3)


def patch_uvs(patch_list):
    """Stack the patches (V, F, per-vertex neck share, opaque flag) and give each its own UV island: the
    photo projection (planar), the faces turned to the photo camera in one atlas corner, the others in the
    other (no texel serves both sides). Returns V, F, per-loop UVs (T, 3, 2), neck share and flag per V."""
    pieces = []
    for Vp, Fp, Wp, Kp in patch_list:
        uvp, _ = C.project(Vp)
        tri_px = uvp[Fp]
        cen = tri_px.mean(1)
        for side in (cen[:, 0] < 0.5 * C.IMG_W, cen[:, 0] >= 0.5 * C.IMG_W):     # one island per side
            if side.any():
                pieces.append((Vp, Fp[side], tri_px[side], Wp, Kp))
    widths = [p[2][..., 0].max() - p[2][..., 0].min() + 4.0 for p in pieces]
    heights = [p[2][..., 1].max() - p[2][..., 1].min() + 4.0 for p in pieces]
    reg = PATCH_REGIONS[0]
    s = min((reg[2] - reg[0]) / sum(widths), (reg[3] - reg[1]) / max(heights), PATCH_TEXELS_PX / TEX)
    Vs, Fs, UVs, Ws, Ks = [], [], [], [], []
    base, x_off = 0, 0.0
    for (Vp, Fp, tri_px, Wp, Kp), w in zip(pieces, widths):
        x0, y0 = tri_px[..., 0].min() - 2.0, tri_px[..., 1].min() - 2.0
        P = Vp[Fp]
        nrm = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        front = np.sum(nrm * (C.CAM_CHAR - P.mean(1)), 1) > 0
        u = x_off + (tri_px[..., 0] - x0) * s
        v = (tri_px[..., 1] - y0) * s
        uv = np.zeros(tri_px.shape)
        for k, rg in enumerate(PATCH_REGIONS):
            m = front if k == 0 else ~front
            uv[m, :, 0] = rg[0] + u[m]
            uv[m, :, 1] = rg[3] - v[m]
        used = np.unique(Fp)
        remap = np.full(len(Vp), -1)
        remap[used] = np.arange(len(used))
        Vs.append(Vp[used])
        Ws.append(Wp[used])
        Ks.append(np.full(len(used), Kp))
        Fs.append(remap[Fp] + base)
        UVs.append(uv)
        base += len(used)
        x_off += w * s
    return np.vstack(Vs), np.vstack(Fs), np.concatenate(UVs, 0), np.concatenate(Ws), np.concatenate(Ks)


def boundary_dists(V, F, hem=False):
    """Distance along the edges to the open boundary: (to its downward part, to any of it[, to the hem's lower boundary
    (hem_seeds)]), capped at 5 cm."""
    E0 = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    Es = np.sort(E0, 1)
    Em, cnt = np.unique(Es, axis=0, return_counts=True)
    bverts = np.unique(Em[cnt == 1].ravel())
    nb_sum = np.zeros_like(V)
    nb_cnt = np.zeros(len(V))
    np.add.at(nb_sum, E0[:, 0], V[E0[:, 1]]); np.add.at(nb_cnt, E0[:, 0], 1)
    np.add.at(nb_sum, E0[:, 1], V[E0[:, 0]]); np.add.at(nb_cnt, E0[:, 1], 1)
    outward = V - nb_sum / np.maximum(nb_cnt, 1)[:, None]
    outward /= np.maximum(np.linalg.norm(outward, axis=1, keepdims=True), 1e-12)
    lower = bverts[outward[bverts, 2] < -0.35] if len(bverts) else bverts
    elen = np.linalg.norm(V[Em[:, 0]] - V[Em[:, 1]], axis=1)

    def edge_dist(seeds):
        dist = np.full(len(V), np.inf)
        dist[seeds] = 0.0
        for _ in range(40):
            d0 = dist.copy()
            np.minimum.at(dist, Em[:, 0], dist[Em[:, 1]] + elen)
            np.minimum.at(dist, Em[:, 1], dist[Em[:, 0]] + elen)
            if np.allclose(np.nan_to_num(d0, posinf=9), np.nan_to_num(dist, posinf=9)):
                break
        return np.minimum(dist, 0.05)
    if hem:
        return edge_dist(lower), edge_dist(bverts), edge_dist(hem_seeds(V, bverts, outward))
    return edge_dist(lower), edge_dist(bverts)


def hem_seeds(V, bverts, outward):
    """The hem's lower boundary (EAR_HEM): boundary vertices whose outward direction, averaged over HEM_EDGE_R along
    the boundary, points down by at least HEM_EDGE_DOWN."""
    if not len(bverts):
        return bverts
    from mathutils.kdtree import KDTree
    Pb, ob = V[bverts], outward[bverts]
    kd = KDTree(len(Pb))
    for i, p in enumerate(Pb):
        kd.insert(p, i)
    kd.balance()
    os_ = np.array([ob[[h[1] for h in kd.find_range(p, HEM_EDGE_R)]].mean(0) for p in Pb])
    os_ /= np.maximum(np.linalg.norm(os_, axis=1, keepdims=True), 1e-12)
    return bverts[os_[:, 2] < HEM_EDGE_DOWN]


def label_runs(m):
    """8-connected components of a boolean image, from its row runs (union-find over the runs): (label per pixel, 0 =
    outside, 1..n; component sizes indexed by label)."""
    H, W = m.shape
    pad = np.zeros((H, W + 2), np.int8)
    pad[:, 1:-1] = m
    dif = np.diff(pad, axis=1)
    ry, rx0 = np.nonzero(dif == 1)                 # run starts (row-major order)
    _, rx1 = np.nonzero(dif == -1)                 # run ends (exclusive), same order
    n = len(ry)
    lab = np.zeros((H, W), np.int64)
    if not n:
        return lab, np.zeros(1)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    rs = np.searchsorted(ry, np.arange(H + 1))
    for y in range(1, H):
        a0, a1, b1 = int(rs[y - 1]), int(rs[y]), int(rs[y + 1])
        if a0 == a1 or a1 == b1:
            continue
        A0, A1 = rx0[a0:a1], rx1[a0:a1]
        lo = np.searchsorted(A1, rx0[a1:b1], side='left')       # previous row's runs ending at or after this start ...
        hi = np.searchsorted(A0, rx1[a1:b1], side='right')      # ... and starting at or before this end (8-connected)
        for j in range(b1 - a1):
            for i in range(int(lo[j]), int(hi[j])):
                ra, rb = find(a0 + i), find(a1 + j)
                if ra != rb:
                    parent[rb] = ra
    root = np.array([find(i) for i in range(n)])
    _, comp = np.unique(root, return_inverse=True)
    ln = rx1 - rx0
    lab[np.repeat(ry, ln), np.concatenate([np.arange(a, b) for a, b in zip(rx0, rx1)])] = np.repeat(comp + 1, ln)
    sizes = np.concatenate([[0.0], np.bincount(comp, weights=ln)])
    return lab, sizes


def patch_seen(uvp, dep, ps, ds, F, uv, al, zb_occ):
    """Which of these (ear-patch) texels the photo camera sees through the main shell's alpha cut: a z-buffer of the main
    shell's faces F (projected vertices ps, depths ds, loop UVs uv) at PATCH_SEEN_SS x the photo resolution, kept where
    their texture alpha (al, nearest texel) is >= 0.5, with the head and hood (zb_occ) in front; a texel is seen when any
    sub-px within PATCH_SEEN_R of its own lies open in front of it (depth tolerance 1.5 mm)."""
    SS, R = PATCH_SEEN_SS, PATCH_SEEN_R
    TEX_ = al.shape[0]
    x0, x1 = int(np.floor(uvp[:, 0].min())) - 3, int(np.ceil(uvp[:, 0].max())) + 3
    y0, y1 = int(np.floor(uvp[:, 1].min())) - 3, int(np.ceil(uvp[:, 1].max())) + 3
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1, C.IMG_W), min(y1, C.IMG_H)
    W, H = (x1 - x0) * SS, (y1 - y0) * SS
    zb = np.full((H, W), np.inf)
    P = (ps[F] - np.array([x0, y0], float)) * SS
    D = ds[F]
    tmin, tmax = P.min(1), P.max(1)
    cand = np.nonzero((tmax[:, 0] >= 0) & (tmin[:, 0] < W) & (tmax[:, 1] >= 0) & (tmin[:, 1] < H))[0]
    for t in cand:
        bx0, bx1 = max(int(np.floor(tmin[t, 0])), 0), min(int(np.ceil(tmax[t, 0])), W - 1)
        by0, by1 = max(int(np.floor(tmin[t, 1])), 0), min(int(np.ceil(tmax[t, 1])), H - 1)
        if bx1 < bx0 or by1 < by0 or (bx1 - bx0 + 1) * (by1 - by0 + 1) > 40000:
            continue
        X, Y = np.meshgrid(np.arange(bx0, bx1 + 1) + 0.5, np.arange(by0, by1 + 1) + 0.5)
        a, b, c = P[t]
        den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(den) < 1e-12:
            continue
        l0 = ((b[1] - c[1]) * (X - c[0]) + (c[0] - b[0]) * (Y - c[1])) / den
        l1 = ((c[1] - a[1]) * (X - c[0]) + (a[0] - c[0]) * (Y - c[1])) / den
        l2 = 1.0 - l0 - l1
        m = (l0 >= -1e-3) & (l1 >= -1e-3) & (l2 >= -1e-3)
        if not m.any():
            continue
        u = l0 * uv[t, 0, 0] + l1 * uv[t, 1, 0] + l2 * uv[t, 2, 0]
        v = l0 * uv[t, 0, 1] + l1 * uv[t, 1, 1] + l2 * uv[t, 2, 1]
        tx = np.clip((np.mod(u, 1.0) * TEX_).astype(int), 0, TEX_ - 1)
        ty = np.clip(((1.0 - v) * TEX_).astype(int), 0, TEX_ - 1)
        m &= al[ty, tx] >= 0.5
        if not m.any():
            continue
        dd = l0 * D[t, 0] + l1 * D[t, 1] + l2 * D[t, 2]
        np.minimum.at(zb, ((Y[m] - 0.5).astype(int), (X[m] - 0.5).astype(int)), dd[m])
    front = np.minimum(zb, np.repeat(np.repeat(zb_occ[y0:y1, x0:x1], SS, 0), SS, 1))
    fmax = front.copy()
    for dy in range(-R, R + 1):
        for dx in range(-R, R + 1):
            fmax = np.maximum(fmax, np.roll(np.roll(front, dy, 0), dx, 1))
    sx = np.clip(((uvp[:, 0] - x0) * SS).astype(int), 0, W - 1)
    sy = np.clip(((uvp[:, 1] - y0) * SS).astype(int), 0, H - 1)
    return dep <= fmax[sy, sx] + 0.0015


def ear_islands(al, cov_t, idx, w_ez, visible, uvp):
    """Clear the small opaque islands (alpha >= 0.5 components of at most EAR_ISLANDS[0] texels) that reach into the ear
    hem's zone, when the photo camera does not see them or sees them as at most EAR_ISLANDS[1] photo px.
    Returns (alpha image, islands cleared)."""
    TEX_ = al.shape[0]
    lab, sizes = label_runs((al >= 0.5) & cov_t)
    L = lab[idx]
    cand = np.zeros(len(sizes), bool)
    cand[np.unique(L[(w_ez > 0) & (L > 0)])] = True
    cand &= sizes <= EAR_ISLANDS[0]
    cand[0] = False
    if not cand.any():
        return al, 0
    on = cand[L]
    nt = np.bincount(L[on], minlength=len(sizes))
    nv = np.bincount(L[on & visible], minlength=len(sizes))
    # photo px the island covers where the photo camera sees it
    sel = on & visible
    key = np.unique(np.stack([L[sel], np.floor(uvp[sel, 1]).astype(np.int64) * 4096
                              + np.floor(uvp[sel, 0]).astype(np.int64)], 1), axis=0) if sel.any() else np.zeros((0, 2), int)
    npx = np.bincount(key[:, 0], minlength=len(sizes)) if len(key) else np.zeros(len(sizes), int)
    clear = cand & ((nv < 0.5 * np.maximum(nt, 1)) | (npx <= EAR_ISLANDS[1]))
    out = np.where(clear[lab] & cov_t, 0.0, al)
    return out, int(clear.sum())


# ----------------------------------------------------------------------------- edge onto the skin
def edge_onto_skin(V, F, src, bvh_head, zb_occ, cap_bvh=None):
    """Where the shell's edge lies over the photo's skin (fringe tips, the part, temples, ear tops) it carries the
    photo's own skin-to-hair ramp: a few mm to 2 cm in front of the skin it floated off the head as a pale strip
    seen off-axis. Each such vertex slides back along its photo camera ray onto the skin (EDGE_SKIN_CLEAR off it),
    fully within EDGE_SKIN_PX[0] of the photo's skin, not beyond EDGE_SKIN_PX[1] into the hair: the part becomes a
    groove, the fringe tips touch the forehead. On its own ray every vertex projects where it did, so the photo
    framing keeps every edge and texel (the bake takes the photo weights from the unmoved normals). Returns the
    moved vertices and the moved share (0..1) per vertex."""
    from mathutils import Vector
    cam = np.asarray(C.CAM_CHAR, float)
    uv, dep = C.project(V)
    skin_px = _dist_to(src['skinish'], 24)
    bg_px = _dist_to(~src['person'], 24)
    d_sk = C.sample_bilinear(skin_px[..., None], uv)[:, 0]
    d_bg = C.sample_bilinear(bg_px[..., None], uv)[:, 0]
    zb_s = np.minimum(zb_occ, FT.zbuffer(uv[F], dep[F], C.IMG_W, C.IMG_H))
    ins = (uv[:, 0] >= 1) & (uv[:, 0] < C.IMG_W - 1) & (uv[:, 1] >= 1) & (uv[:, 1] < C.IMG_H - 1)
    ui = np.clip(uv[:, 0].astype(int), 0, C.IMG_W - 1)
    vi = np.clip(uv[:, 1].astype(int), 0, C.IMG_H - 1)
    seen = ins & (dep <= zb_s[vi, ui] + 0.002)
    w = (1.0 - C.smoothstep(EDGE_SKIN_PX[0], EDGE_SKIN_PX[1], d_sk)) * C.smoothstep(6.0, 14.0, d_bg) * seen
    # only in the part zone (the shell covers it at the photo framing). Along the temples and the fringe tips the
    # skin beside the shell's edge shows at the photo framing, and the head's baked occlusion (build_character
    # bake_head_ao: the shell is an occluder) darkens it where the edge comes down onto it (dark wedges): there
    # the head's own texture must carry the junction instead (face_texture's junction zone)
    zone = C.gaussian_blur(_dilate(src['part'], EDGE_SKIN_PART_PX).astype(float), 2.0)
    w = w * np.clip(C.sample_bilinear(zone[..., None], uv)[:, 0], 0.0, 1.0)
    out = V.copy()
    moved = np.zeros(len(V))
    for i in np.nonzero(w > 0.01)[0]:
        ray = V[i] - cam
        dirn = ray / np.linalg.norm(ray)
        hit = bvh_head.ray_cast(Vector(V[i]), Vector(dirn), EDGE_SKIN_REACH)
        if hit[0] is None:
            continue
        cosn = abs(float(np.dot(np.array(hit[1]), dirn)))
        if cosn < 0.25:                      # the skin seen too obliquely (a silhouette): leave it
            continue
        back = hit[3] - EDGE_SKIN_CLEAR / cosn
        if cap_bvh is not None:              # never behind the cards' cap (it would show in front)
            hc = cap_bvh.ray_cast(Vector(V[i]), Vector(dirn), EDGE_SKIN_REACH)
            if hc[0] is not None:
                back = min(back, hc[3] - 0.001)
        if back <= 0.0:
            continue
        out[i] = V[i] + dirn * back * w[i]
        moved[i] = w[i]
    return out, moved


def envelope_inner(V, F, vnn, n_main, opaque_f, Xh, Th, Xo, To, pivot, views=INNER_VIEWS):
    """INNER_LIGHT: True per vertex of the main shell (the first n_main of V) where a view of the idle envelope sees its
    inner side: the head (KM_Head and the shell with its patches) turned by (yaw, pitch) deg about pivot (yaw about the
    vertical, pitch about the left-right axis), the hood / tee (Xo, To) left where they are; the photo camera then lies
    on the vertex's inner side (its normal vnn faces away from it) and nothing opaque lies between (rays: KM_Head, the
    shell's faces opaque_f (F rows the photo framing does not cut away), the hood). Returns (seen, per-view counts)."""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    cam = np.asarray(C.CAM_CHAR, float)
    pivot = np.asarray(pivot, float)
    Fo = F[opaque_f]
    Xs = np.vstack([Xh, V])
    Ts = np.vstack([Th, Fo + len(Xh)])
    bvh_s = BVHTree.FromPolygons([tuple(p) for p in Xs], [tuple(int(i) for i in t) for t in Ts])
    seen = np.zeros(n_main, bool)
    P = V[:n_main]
    Nn = vnn[:n_main]
    counts = []
    for yaw, pitch in views:
        a, b = math.radians(yaw), math.radians(pitch)
        Rz = np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])
        Rx = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(b), -math.sin(b)], [0.0, math.sin(b), math.cos(b)]])
        R = Rz @ Rx                                         # world from the head's frame
        cam_h = R.T @ (cam - pivot) + pivot                 # the camera and the hood in the head's frame
        bvh_o = None
        if len(Xo):
            Xo_h = (Xo - pivot) @ R + pivot
            bvh_o = BVHTree.FromPolygons([tuple(p) for p in Xo_h], [tuple(int(i) for i in t) for t in To])
        d = cam_h[None, :] - P
        dist = np.linalg.norm(d, axis=1)
        d /= dist[:, None]
        back = np.sum(Nn * d, 1) < -INNER_BACK          # (clearly its inner side: not the outline grazed edge-on)
        n_v = 0
        for i in np.nonzero(back & ~seen)[0]:
            o = Vector(P[i] + d[i] * 0.0015)
            dv = Vector(d[i])
            if bvh_s.ray_cast(o, dv, dist[i])[0] is not None:
                continue
            if bvh_o is not None and bvh_o.ray_cast(o, dv, dist[i])[0] is not None:
                continue
            seen[i] = True
            n_v += 1
        counts.append(n_v)
    return seen, counts


def _edge_dist_from(V, F, seeds, cap=0.05):
    """Distance along the mesh's edges (F) from the vertices `seeds` (bool or index array), capped at `cap` m."""
    Em = np.unique(np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1), axis=0)
    elen = np.linalg.norm(V[Em[:, 0]] - V[Em[:, 1]], axis=1)
    dist = np.full(len(V), np.inf)
    dist[seeds] = 0.0
    for _ in range(60):
        d0 = dist.copy()
        np.minimum.at(dist, Em[:, 0], dist[Em[:, 1]] + elen)
        np.minimum.at(dist, Em[:, 1], dist[Em[:, 0]] + elen)
        if np.array_equal(np.nan_to_num(d0, posinf=9), np.nan_to_num(dist, posinf=9)):
            break
    return np.minimum(dist, cap)


def side_slide(V, F, src, bvh_head, zb_occ, cap_bvh=None, bvh_hood=None):
    """SIDE_SLIDE (r9): the hair's lower part beside the temples and over the ear tops lies where the radial surface put
    it (the curtain's radius), up to 6 cm in front of what the photo shows it against (the ear's top, the side of the
    head): right from the photo framing, but a head turn of ~17 deg moves it off that by depth x tan(yaw) (a
    ruler-straight cut floating over the cheek in front of the ear, a dark block over the ear top). The hair's last
    SIDE_SLIDE_LEN above such an edge (along the mesh) recedes along its own photo camera rays toward the head: the edge
    by the whole way (at most SIDE_SLIDE_MAX, SIDE_SLIDE_CLEAR off the head; the reach smoothed over the mesh), fading
    out smoothly over SIDE_SLIDE_LEN: a curtain that tucks in toward the ear instead of a shelf (r9 first try: only the
    last 7 mm moved, the whole way: a near-horizontal, streaky shelf from the side). Every vertex projects where it did,
    so every face covers the same photo pixels with the same texels (the photo framing keeps its edges and colours; the
    bake takes the photo weights from the unmoved normals, the lighting from the moved ones, as edge_onto_skin). The
    edge: boundary vertices whose photo px lie within SIDE_SLIDE_SKIN_PX of the photo's skin (ears included), outside
    the face's middle (SIDE_SLIDE_X), between the rows SIDE_SLIDE_ROWS. Returns (moved V, moved share per vertex)."""
    from mathutils import Vector
    cam = np.asarray(C.CAM_CHAR, float)
    uv, dep = C.project(V)
    E0 = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    Es, cnt = np.unique(np.sort(E0, 1), axis=0, return_counts=True)
    bverts = np.unique(Es[cnt == 1].ravel())
    skin_px = _dist_to(src['skinish'], 24)
    d_sk = C.sample_bilinear(skin_px[..., None], uv)[:, 0]
    side = (((uv[:, 0] < SIDE_SLIDE_X[0]) & ('R' in SIDE_SLIDE_SIDES)) |
            ((uv[:, 0] > SIDE_SLIDE_X[1]) & ('L' in SIDE_SLIDE_SIDES)))
    seed = np.zeros(len(V), bool)
    seed[bverts] = True
    seed &= (d_sk <= SIDE_SLIDE_SKIN_PX) & side & (uv[:, 1] > SIDE_SLIDE_ROWS[0]) & (uv[:, 1] < SIDE_SLIDE_ROWS[1])
    if not seed.any():
        return V.copy(), np.zeros(len(V))
    dist = _edge_dist_from(V, F, seed, cap=2 * max(SIDE_SLIDE_LEN, SIDE_SLIDE_L_LEN or 0.0))
    Em = np.unique(np.sort(E0, 1), axis=0)
    fair_d, fair_e, fair_x = SIDE_SLIDE_FAIR if SIDE_SLIDE_FAIR else (0, 0, 0)
    if fair_d:
        # (the graph distance zigzags along the mesh's edges: smoothed, the falloff runs parallel to the edge)
        dist = smooth_field(dist, Em, fair_d, lam=0.5, mask=dist < 2 * max(SIDE_SLIDE_LEN, SIDE_SLIDE_L_LEN or 0.0), fixed=seed)
    len_v = np.full(len(V), SIDE_SLIDE_LEN)
    if SIDE_SLIDE_L_LEN is not None:
        len_v = np.where(uv[:, 0] > SIDE_SLIDE_X[1], SIDE_SLIDE_L_LEN, len_v)
    w = 0.5 * (1.0 + np.cos(math.pi * np.clip(dist / len_v, 0.0, 1.0))) * side
    zone = w > 0.005
    ray = V - cam
    dirs = ray / np.linalg.norm(ray, axis=1, keepdims=True)
    reach = np.full(len(V), np.nan)
    for i in np.nonzero(zone)[0]:
        hit = bvh_head.ray_cast(Vector(V[i]), Vector(dirs[i]), SIDE_SLIDE_REACH)
        if hit[0] is None:
            continue
        back = hit[3] - SIDE_SLIDE_CLEAR / max(abs(float(np.dot(np.array(hit[1]), dirs[i]))), 0.3)
        if cap_bvh is not None:                    # never behind the cards' cap (it would show in front)
            hc = cap_bvh.ray_cast(Vector(V[i]), Vector(dirs[i]), SIDE_SLIDE_REACH)
            if hc[0] is not None:
                back = min(back, hc[3] - 0.001)
        reach[i] = max(back, 0.0)
    if SIDE_SLIDE_L_MISS and 'L' in SIDE_SLIDE_SIDES and 'L' in SIDE_SLIDE_EAR_DEPTH:
        # (r9b: on Kyle's left the rays beside the ear's rim slide to the rim's depth)
        lm_ = (zone & ~np.isfinite(reach) & (uv[:, 0] > SIDE_SLIDE_L_X[0]) & (uv[:, 0] < SIDE_SLIDE_L_X[1]))
        cos_ax = np.abs(dirs @ np.asarray(C.CAM_FORWARD, float))
        tgt = SIDE_SLIDE_EAR_DEPTH['L'] + SIDE_SLIDE_L_MISS_GAP
        reach = np.where(lm_, np.maximum((tgt - dep) / np.maximum(cos_ax, 0.3), 0.0), reach)
        log(f'side slide: {int(lm_.sum())} rays beside Kyle\'s left ear slide to its rim depth ({tgt:.3f} m)')
    # (a ray that misses the head within reach does not move; the reach is smoothed over the zone, never past a vertex's
    # own: with the misses extrapolated, edge triangles between tucked and untucked vertices stood out as thin slivers
    # from the side)
    ok = np.isfinite(reach)
    max_v = np.where(uv[:, 0] > SIDE_SLIDE_X[1], SIDE_SLIDE_L_MAX, SIDE_SLIDE_MAX) if SIDE_SLIDE_L_MISS else SIDE_SLIDE_MAX
    r_f = np.minimum(np.where(ok, reach, 0.0), max_v)
    # (the reach eroded first, among the vertices whose rays hit the head: a smoothed reach capped by each vertex's own
    # left the cap's jaggies in place)
    r_e = np.where(ok, r_f, np.inf)
    ez = zone & ok
    em_ = ez[Em[:, 0]] & ez[Em[:, 1]]
    for _ in range(fair_e):
        m_ = r_e.copy()
        np.minimum.at(m_, Em[em_, 0], r_e[Em[em_, 1]])
        np.minimum.at(m_, Em[em_, 1], r_e[Em[em_, 0]])
        r_e = m_
    r_e = np.where(ok, r_e, 0.0)
    r_s = smooth_field(r_e, Em, SIDE_SLIDE_SMOOTH, lam=0.5, mask=zone)
    r_s = np.minimum(np.minimum(r_s, r_f), max_v)
    # (and none near a miss: where hits and misses alternate along the edge, the ear's rim grazed, the faces between them
    # stretched into thin dark blades from the side)
    miss = (zone & ~ok).astype(float)
    near_miss = smooth_field(miss, Em, SIDE_SLIDE_MISS_RINGS, lam=0.5, mask=zone)
    r_s = r_s * np.clip(1.0 - 3.0 * near_miss, 0.0, 1.0)
    disp = np.where(zone, r_s * w, 0.0)
    if fair_x:
        # (the displacement itself smoothed over the zone and one ring around it, never past a vertex's own reach)
        ring = zone.copy()
        ring[Em[zone[Em[:, 0]], 1]] = True
        ring[Em[zone[Em[:, 1]], 0]] = True
        # (vertices whose rays miss the head stay put: smoothed into and clipped there, they made a vertical step)
        disp = smooth_field(disp, Em, fair_x, lam=0.5, mask=ring, fixed=~zone | ~ok)
        disp = np.clip(np.minimum(disp, np.where(ok, r_f, 0.0)), 0.0, max_v)
    out = V + dirs * disp[:, None]
    n_hood = 0
    if bvh_hood is not None:                       # (never closer to the hood than HOOD_GAP: those keep their place)
        for i in np.nonzero(zone & (r_s * w > 1e-5))[0]:
            if bvh_hood.find_nearest(Vector(out[i]), HOOD_GAP)[0] is not None:
                out[i] = V[i]
                n_hood += 1
    mv = np.linalg.norm(out - V, axis=1)
    log(f'side slide: {int(seed.sum())} edge vertices, {int(zone.sum())} in the zone ({int(ok.sum())} with the head in '
        f'reach), {int((mv > 1e-4).sum())} moved ({n_hood} kept off the hood); mean {1000 * float(mv[mv > 1e-4].mean()) if (mv > 1e-4).any() else 0.0:.1f} mm, '
        f'max {1000 * float(mv.max()):.1f} mm')
    return out, np.where(zone, w, 0.0)


# ----------------------------------------------------------------------------- skinning
NECK_Z_TOP = 1.640             # m: the scalp (head) never takes neck share
NECK_SMOOTH = 40               # Laplacian passes of the shell's neck share over its mesh (~2 cm)
SHARE_REACH = (0.012, 0.030)   # m: card / cap vertices this far from the shell blend back to their own share
HOOD_NECK = (0.012, 0.006)     # m from the hood: the shell's neck share rises to 1 over this range


def _neck_share_of(ob):
    """Per-vertex 'neck' weight of an object (0 where it has none)."""
    w = np.zeros(len(ob.data.vertices))
    gi = {g.name: g.index for g in ob.vertex_groups}
    if C.BONE_NECK in gi:
        for v in ob.data.vertices:
            for g in v.groups:
                if g.group == gi[C.BONE_NECK]:
                    w[v.index] = g.weight
    return w


def _write_neck_share(ob, wn):
    """'head' = 1 - share, 'neck' = share (groups created if missing, every vertex rewritten)."""
    gh = ob.vertex_groups.get(C.BONE_HEAD) or ob.vertex_groups.new(name=C.BONE_HEAD)
    gn = ob.vertex_groups.get(C.BONE_NECK) or ob.vertex_groups.new(name=C.BONE_NECK)
    wr = np.round(np.clip(wn, 0.0, 1.0), 3)
    zero = np.nonzero(wr <= 0.0)[0].tolist()
    if zero:
        gn.remove(zero)
    for wv in np.unique(wr):
        ids = np.nonzero(wr == wv)[0].tolist()
        gh.add(ids, float(1.0 - wv), 'REPLACE')
        if wv > 0:
            gn.add(ids, float(wv), 'REPLACE')


def shell_neck_share(V, F, head, bvh_hood=None):
    """Neck share per (main) shell vertex: KM_Head's share at the nearest skin vertex (both posed), none above
    NECK_Z_TOP, smoothed over the shell's mesh: one smooth field that the patches, the cards and the cap copy.
    Within HOOD_NECK of the hood it rises to 1: there the hair moves with the neck as the hood does (with the head
    at its look clamps and a deep breath a long face beside the neck crossed the hood)."""
    from mathutils.kdtree import KDTree
    co_h, wh_h = HR.head_neck_weights(head)
    kd = KDTree(len(co_h))
    for i, p in enumerate(co_h):
        kd.insert(p, i)
    kd.balance()
    w0 = np.array([wh_h[kd.find(p)[1]] for p in V])
    w0[V[:, 2] > NECK_Z_TOP] = 0.0
    E = np.unique(np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1), axis=0)
    w = np.clip(smooth_field(w0, E, NECK_SMOOTH, lam=0.5), 0.0, 1.0)
    if bvh_hood is not None:
        from mathutils import Vector
        dh = np.full(len(V), np.inf)
        for i, p in enumerate(V):
            hit = bvh_hood.find_nearest(Vector(p), HOOD_NECK[0])
            if hit[0] is not None:
                dh[i] = hit[3]
        t = C.smoothstep(HOOD_NECK[0], HOOD_NECK[1], np.minimum(dh, 1.0))
        w = w + (1.0 - w) * t
    return w


def _bary(p, a, b, c):
    v0, v1, v2 = b - a, c - a, p - a
    d00, d01, d11 = v0 @ v0, v0 @ v1, v1 @ v1
    d20, d21 = v2 @ v0, v2 @ v1
    den = d00 * d11 - d01 * d01
    if abs(den) < 1e-18:
        return np.array([1.0, 0.0, 0.0])
    v = (d11 * d20 - d01 * d21) / den
    w = (d00 * d21 - d01 * d20) / den
    out = np.clip(np.array([1.0 - v - w, v, w]), 0.0, 1.0)
    return out / max(out.sum(), 1e-12)


def closest_share(P, bvh, V, F, wn, own, reach=SHARE_REACH):
    """The shell's share at the closest shell point of each P (barycentric), blending to `own` from reach[0] to
    reach[1] away from the shell (own beyond). Returns (N,)."""
    from mathutils import Vector
    out = np.array(own, float).copy()
    for i, p in enumerate(P):
        loc, _, fi, d = bvh.find_nearest(Vector(p), reach[1])
        if loc is None:
            continue
        tri = F[fi]
        ws = float(_bary(np.array(loc), V[tri[0]], V[tri[1]], V[tri[2]]) @ wn[tri])
        t = float(C.smoothstep(reach[0], reach[1], d))
        out[i] = ws * (1.0 - t) + out[i] * t
    return out


def adopt_shell_share(ob, bvh, V, F, wn):
    """Give a hair mesh (KM_Hair, KM_HairCap; world == character frame) the shell's neck share at its closest
    shell point (closest_share). Returns stats."""
    me = ob.data
    n = len(me.vertices)
    co = np.empty(n * 3, np.float32)
    me.vertices.foreach_get('co', co)
    M = np.asarray(ob.matrix_world, float)
    X = co.reshape(-1, 3).astype(np.float64) @ M[:3, :3].T + M[:3, 3]
    own = _neck_share_of(ob)
    w = closest_share(X, bvh, V, F, wn, own)
    _write_neck_share(ob, w)
    return dict(changed=int((np.abs(w - own) > 0.01).sum()), max_change=round(float(np.abs(w - own).max()), 3),
                neck_weighted=int((w > 0.005).sum()))


# ----------------------------------------------------------------------------- build
def fill_pinholes(ex, E, room, vis, uv, zb_occ, n_max=PINHOLE_DIRS):
    """Pinholes in the existence field: negative components of at most n_max directions, enclosed by shell. The photo
    trims the shell wherever it sees skin in front of it; seen through a gap (beside Kyle's right ear lobe, whose
    rendered outline is narrower than the photo's) a direction on the far side of the back hair was trimmed although
    nothing but the background lies behind it: a see-through pinhole, and the strand ends (lock_ends) cut lock-shaped
    slits up from its rim, through which KM_HairCap and the background showed from behind. Such pinholes are filled
    (with the least existence of their rim), and so are the ones the photo camera does not see; a pinhole that shows
    the head or the hood behind it at the photo framing stays (the trim shows the photo's skin / clothing there).
    Returns (field, directions filled)."""
    n = len(ex)
    neg = ex <= 0.0
    nb = [[] for _ in range(n)]
    for a, b in E:
        nb[a].append(b)
        nb[b].append(a)
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < C.IMG_W) & (uv[:, 1] >= 0) & (uv[:, 1] < C.IMG_H)
    ui = np.clip(uv[:, 0].astype(int), 0, C.IMG_W - 1)
    vi = np.clip(uv[:, 1].astype(int), 0, C.IMG_H - 1)
    nothing_behind = ~inside | ~np.isfinite(zb_occ[vi, ui])
    out = np.array(ex, float).copy()
    seen = np.zeros(n, bool)
    filled = 0
    for s in np.nonzero(neg)[0]:
        if seen[s]:
            continue
        comp, st = [], [s]
        seen[s] = True
        while st:
            u = st.pop()
            comp.append(u)
            for w in nb[u]:
                if neg[w] and not seen[w]:
                    seen[w] = True
                    st.append(w)
        if len(comp) > n_max:
            continue
        m = np.array(comp)
        if not (room[m].all() and (~vis[m] | nothing_behind[m]).all()):
            continue
        rim = np.unique([w for u in comp for w in nb[u] if not neg[w]])
        out[m] = max(float(ex[rim].min()), 0.5) if len(rim) else 0.5
        filled += len(m)
    return out, filled


def _scalp(P):
    """Directions whose head point lies above the hair's hairline (hair.py: crown, sides, sideburns)."""
    try:
        k = HR.ctx()
        Pu = HR.unposed(k, P)
        az, el = HR.azel(k, Pu)
        return el >= HR.hairline_el(az) + 1.5
    except Exception as e:  # pragma: no cover
        C.degraded('hair_shell', 'scalp region unavailable (hair.ctx / unposed / azel / hairline_el): the shell '
                   'covers only the cards there', e)
        return np.zeros(len(P), bool)


def build(collection=None):
    """KM_HairShell (see the module docstring). With INNER_LIGHT and INNER_KEEP_PHOTO the shell is first baked without
    INNER_LIGHT up to its colours (the reference: what the photo framing renders), then built."""
    global INNER_LIGHT
    build.inner_ref = None
    if INNER_LIGHT and INNER_KEEP_PHOTO:
        keep_dbg = getattr(build, 'keep_texdbg', False)
        INNER_LIGHT, build._ref_pass, build.keep_texdbg = False, True, False
        try:
            log('inner light: reference pass (the shell without INNER_LIGHT, up to its colours)')
            _build_once(collection)
        finally:
            INNER_LIGHT, build._ref_pass, build.keep_texdbg = True, False, keep_dbg
    return _build_once(collection)


def _build_once(collection=None):
    import bpy
    from mathutils.kdtree import KDTree
    t0 = time.time()
    spec = C.spec()
    Fr = HD.Frames(spec)
    head = bpy.data.objects.get(C.OBJ_HEAD)
    cards = bpy.data.objects.get(C.OBJ_HAIR)
    if head is None or cards is None:
        log('needs KM_Head and KM_Hair in the scene (build_character order): skipped')
        return {}
    old = bpy.data.objects.get(OBJ_SHELL)
    if old is not None:
        bpy.data.objects.remove(old, do_unlink=True)

    c = Fr.canon_to_char(np.array([STAR_CANON]))[0]
    Xh, Th = _mesh_world(head)
    obstacles = [(Xh, Th)]
    # the lashes are no obstacle: thin coverage strands the hair may lie over (the clumped lashes of 2026-11-28 reach
    # 8-11 mm forward of the lid: clearing them pushed the shell out over Kyle's left outer eye corner, a flat dark
    # surface across the corner and the outer lashes from +30 to +90 deg)
    for name in (C.OBJ_EYE_L, C.OBJ_EYE_R):
        o = bpy.data.objects.get(name)
        if o is not None and o.type == 'MESH':
            obstacles.append(_mesh_world(o))
    bvh_head, _, _ = _bvh(obstacles)
    hood_parts = [_mesh_world(o) for o in (bpy.data.objects.get(C.OBJ_HOODIE), bpy.data.objects.get(C.OBJ_TEE)) if o is not None]
    bvh_hood, Xhood, Thood = _bvh(hood_parts) if hood_parts else (None, np.zeros((0, 3)), np.zeros((0, 3), int))
    Xc, Tc = _mesh_world(cards)

    # --- directions and the cards' outer envelope
    D, F, E = icosphere(ICO_SUBDIV)
    n = len(D)
    vc = Xc - c
    rc = np.linalg.norm(vc, axis=1)
    dc = vc / rc[:, None]
    kd = KDTree(len(dc))
    for i, d in enumerate(dc):
        kd.insert(d, i)
    kd.balance()
    chord = 2 * math.sin(math.radians(ENV_RADIUS_DEG) / 2)
    r_env = np.full(n, np.nan)
    cnt = np.zeros(n, int)
    for i, d in enumerate(D):
        hits = kd.find_range(d, chord)
        if hits:
            rr = rc[[h[1] for h in hits]]
            cnt[i] = len(rr)
            r_env[i] = np.percentile(rr, ENV_PERCENTILE)
    log(f'{n} directions; cards cover {(cnt >= 3).sum()} ({time.time() - t0:.1f}s)')

    # --- obstacles along each direction
    R_OUT = 0.40
    t_in, n_head = _cast_many(bvh_head, c + D * R_OUT, -D, R_OUT, normals=True)
    r_head = R_OUT - t_in                                   # outermost skin / ear / eye surface
    n_head *= np.where(np.sum(n_head * D, 1) < 0, -1.0, 1.0)[:, None]      # outward
    r_hood = _cast_many(bvh_hood, np.repeat(c[None, :], n, 0), D, R_OUT) if bvh_hood is not None else np.full(n, np.nan)
    r_hood = np.where(np.isnan(r_hood), np.inf, r_hood)
    r_min = r_head + CLEAR_HEAD
    # the cards' opaque cap (hair.py) stays under the shell (it poked through at the crown)
    cap = bpy.data.objects.get(C.OBJ_HAIR_CAP)
    cap_hit = np.zeros(n, bool)
    if cap is not None and cap.type == 'MESH' and len(cap.data.polygons):
        bvh_cap, _, _ = _bvh([_mesh_world(cap)])
        t_cap = _cast_many(bvh_cap, c + D * R_OUT, -D, R_OUT)
        r_cap = R_OUT - t_cap
        cap_hit = np.isfinite(r_cap)
        r_min = np.where(cap_hit, np.maximum(r_min, r_cap + 0.0012), r_min)
    r_max = r_hood - CLEAR_HOOD
    room = np.isfinite(r_head) & (r_min < r_max - 0.001)
    # the clearance surface, rounded: no ledge where it steps out over the ears (a dark, down-facing
    # fold showed beside the ear at the photo framing)
    r_min_s = np.where(np.isfinite(r_min), r_min, 0.0)
    for _ in range(2):
        g_ = r_min_s.copy()
        np.maximum.at(g_, E[:, 0], r_min_s[E[:, 1]])
        np.maximum.at(g_, E[:, 1], r_min_s[E[:, 0]])
        r_min_s = g_
    r_min_s = smooth_field(r_min_s, E, 4, mask=np.isfinite(r_min))
    r_min_s = np.where(np.isfinite(r_min), np.minimum(np.maximum(r_min_s, r_min), np.maximum(r_max - 0.001, r_min)), r_min)
    log(f'obstacles cast ({time.time() - t0:.1f}s)')

    # --- the scalp above the hairline (crown, sides) and sideburns in front of the ears (from
    # KM_Head's own ears, so bigger or moved ears move them): the shell covers them even where the
    # cards stop short (the curtain over the temple ended in a horizontal cut above a bald band)
    Ph = c + D * np.where(np.isfinite(r_head), r_head, 0.1)[:, None]
    scalp = _scalp(Ph)
    rng_ = head.get('km_ear_vertex_ranges')
    sideburn = np.zeros(n, bool)
    for a_, b_, *rest in (rng_ or []):
        Pe = Xh[int(a_):int(b_)]
        if len(Pe) < 10:
            continue
        sgn = np.sign(Pe[:, 0].mean() - c[0])
        y_front = np.percentile(Pe[:, 1], 2)
        z_top, z_bot = np.percentile(Pe[:, 2], 98), np.percentile(Pe[:, 2], 2)
        dy = y_front - Ph[:, 1]                                   # > 0: in front of the ear
        z_lo = z_bot + SIDEBURN_LOW * (z_top - z_bot) + SIDEBURN_SLANT * np.maximum(dy, 0.0)
        sideburn |= (((Ph[:, 0] - c[0]) * sgn > 0.045) & (dy > -0.003) & (dy < SIDEBURN_W)
                     & (Ph[:, 2] > z_lo) & (Ph[:, 2] < z_top + 0.02))
    fill = scalp | sideburn

    # --- radius: the cards' envelope; where the cards stop it continues their surface for a few
    # directions (a curtain extended where the photo shows more of it), but the scalp and the
    # sideburns lie on the skin
    cov = smooth_field((cnt >= 3).astype(float), E, 3)
    r_env_f = np.where(np.isnan(r_env), 0.0, r_env)
    r_env_f = smooth_field(r_env_f, E, 4, mask=cnt >= 3)
    r_thin = np.where(np.isfinite(r_min), r_min_s + EXT_THICK, 0.1)
    r_x, hops = _extrapolate(r_env_f - INSET, cnt >= 3, E, 12)
    w_near = np.where(fill, 0.0, C.smoothstep(9.0, 2.0, hops))
    r_far = r_thin + (np.maximum(np.nan_to_num(r_x, nan=0.0), r_thin) - r_thin) * w_near
    w_env = np.where(cnt >= 3, C.smoothstep(0.35, 0.85, cov), 0.0)
    r = np.where(cnt >= 3, r_far + (r_env_f - INSET - r_far) * w_env, r_far)
    r = np.where(np.isfinite(r_min), np.maximum(r, r_min_s), r)
    r = np.where(room, np.minimum(r, r_max), r)
    # below the ear lobes the curtains hang free: the cards' ragged tips left creases and facets there (dark
    # folded sheets at the photo framing): smooth it harder (before the outline fit, which then corrects
    # the outline smoothly)
    z_dir = (c + D * np.nan_to_num(r, nan=0.1)[:, None])[:, 2]
    w_low = C.smoothstep(SMOOTH_LOW[0], SMOOTH_LOW[1], z_dir) * C.smoothstep(SMOOTH_LOW[2], SMOOTH_LOW[3], z_dir) * room
    for _ in range(SMOOTH_LOW_ITERS):
        r_s = smooth_field(np.nan_to_num(r, nan=0.1), E, 1, lam=0.5, mask=room)
        r = np.where(room, np.clip(r + (r_s - r) * w_low, r_min_s, r_max), r)

    # --- photo sources, z-buffer of the head and hood
    src = photo_sources()
    hair_mask = src['hair']
    H_, W_ = hair_mask.shape
    px_occ = np.vstack([Xh] + ([Xhood] if len(Xhood) else []))
    T_occ = np.vstack([Th] + ([Thood + len(Xh)] if len(Xhood) else []))
    pp, dd = C.project(px_occ)
    # (the face and the hood apart from the ears: what hides the ear patch's front edge from the photo camera)
    ear_vm = np.zeros(len(px_occ), bool)
    for a_, b_, *rest in (rng_ or []):
        ear_vm[int(a_):int(b_)] = True
    ear_tri = ear_vm[T_occ].all(1)
    zb_face = FT.zbuffer(pp[T_occ[~ear_tri]], dd[T_occ[~ear_tri]], C.IMG_W, C.IMG_H)
    zb_occ = (np.minimum(zb_face, FT.zbuffer(pp[T_occ[ear_tri]], dd[T_occ[ear_tri]], C.IMG_W, C.IMG_H))
              if ear_tri.any() else zb_face)

    def photo_lookup(P, N, zb=zb_occ, tol=0.002):
        uv, dep = C.project(P)
        view = C.CAM_CHAR - P
        view /= np.linalg.norm(view, axis=1, keepdims=True)
        facing = np.sum(N * view, 1)
        inside = (uv[:, 0] >= 1) & (uv[:, 0] < C.IMG_W - 1) & (uv[:, 1] >= 1) & (uv[:, 1] < C.IMG_H - 1)
        ui = np.clip(uv[:, 0].astype(int), 0, C.IMG_W - 1)
        vi = np.clip(uv[:, 1].astype(int), 0, C.IMG_H - 1)
        vis = inside & (dep <= zb[vi, ui] + tol)
        return uv, dep, facing, vis, ui, vi

    # over the ears the photo shows hair down to the visible lower ear: there the shell may grow at
    # grazing angles too (it wraps the upper pinna)
    ear_pts = np.vstack([Xh[int(a):int(b)] for a, b, *_ in rng_]) if rng_ else np.zeros((0, 3))
    kd_e = None
    if len(ear_pts):
        kd_e = KDTree(len(ear_pts))
        for i, p in enumerate(ear_pts):
            kd_e.insert(p, i)
        kd_e.balance()
    # the skin under each direction: where the photo camera sees it, the photo must show hair over it
    # too before the shell may grow there (a point hugging the jaw near its silhouette projects onto
    # the hair behind the jaw, but the hair is not on the jaw)
    uv_h, _, facing_h, vis_h, _, _ = photo_lookup(Ph, n_head)
    s_h = np.where(vis_h, C.sample_bilinear(src['sdf'][..., None], uv_h)[:, 0], np.inf)

    def existence(r, zb_self=None):
        """Smooth existence field (px-like units, > 0 = shell) at the radii r."""
        P = c + D * r[:, None]
        uv, dep, facing, vis, ui, vi = photo_lookup(P, D)
        if zb_self is not None:                    # the shell hides itself (temples behind the curtains)
            vis &= dep <= zb_self[vi, ui] + 0.003
        s = C.sample_bilinear(src['sdf'][..., None], uv)[:, 0]
        ear_d = np.array([kd_e.find(p)[2] for p in P]) if kd_e is not None else np.full(n, np.inf)
        near_ear = ear_d < 0.022
        fa = np.abs(facing)
        skin_near = src['skin_zone'][vi, ui]
        # the photo adds shell where it sees hair the cards miss (reaching MARGIN_PX past the hair's
        # edge over skin: the matte cuts the edge), and removes it wherever it sees skin in front
        # (near a silhouette of the head the projection says nothing about the depth of the hair:
        # the skin under the shell must face the camera too, except over the upper ears)
        # Two exposed zones where the skin under the shell cannot settle it: over the ear tops the photo's
        # hair falls over the helix (the shell in front of the ear is cut at the photo's hair edge, not at
        # the ear's), and on Kyle's left the lock hangs in front of the jaw edge
        # (only where the shell lies at the ear: the front curtain over the temple, which the photo camera
        # sees in front of the ear, would hang down as a narrow tab beside the cheek from the side)
        ez = vis & src['ear_zone'][vi, ui] & (ear_d < EAR_ZONE_MM) & EAR_ZONE_SHELL
        zone = ez | (vis & src['jaw_zone'][vi, ui]) if JAW_LOCK else ez
        # over the ear tops the colour classifier decides (the traced outline holds the ear's rim)
        s = np.where(ez, np.minimum(s, C.sample_bilinear(src['sdf_strict'][..., None], uv)[:, 0]), s)
        reach = vis & (((facing > 0.30) & ((facing_h > 0.35) | ~vis_h | (facing > 0.6))) | (near_ear & (facing > 0.0))
                       | (zone & (facing > 0.0)))
        s_ext = np.where(zone, s, np.minimum(s, s_h))
        e_ext = np.where(reach, np.where(skin_near, s_ext + MARGIN_PX, s_ext - 2.0), -10.0)
        e_card = (cov - 0.5) * 20.0
        e_scalp = np.where(fill, 10.0, -10.0)
        # the cards' cap (hair.py) hangs under the curtains: wherever the camera sees the shell's place over
        # it and the photo shows hair there, the shell covers it (else the flat cap shows in front of the
        # shell's far side below the ears)
        e_cap = np.where(cap_hit & vis, s + MARGIN_PX, -10.0)
        e = np.maximum(np.maximum(np.maximum(e_card, e_scalp), e_ext), e_cap)
        trim = vis & (fa > 0.02) & skin_near
        e = np.where(trim, np.minimum(e, s + MARGIN_PX), e)
        e = np.where(room, e, -10.0)
        return np.clip(e, -10.0, 10.0), dict(uv=uv, facing=facing, vis=vis, s=s, decide=trim, reach=reach, near_ear=near_ear)

    ex, info = existence(r)
    log(f'existence: {int((ex > 0).sum())} directions (cards {int((cov > 0.5).sum())}, scalp {int(scalp.sum())}, '
        f'sideburns {int((sideburn & ~scalp & (cov <= 0.5)).sum())} beyond the cards, photo trims '
        f'{int(info["decide"].sum())}) ({time.time() - t0:.1f}s)')

    # --- outline fit to the eroded hair mask (rows: left/right edges; columns: the top)
    target = _erode(src['hair_fit'], SIL_ERODE)

    def robust(row):
        k9 = np.convolve(row.astype(float), np.ones(9), mode='same')
        xs = np.nonzero((k9 >= 6) & row)[0]
        return (xs.min(), xs.max()) if len(xs) else (np.nan, np.nan)
    rows = np.where(target.any(1))[0]
    cols = np.where(target.any(0))[0]
    xl_t = np.full(H_, np.nan); xr_t = np.full(H_, np.nan)
    for y in rows:
        xl_t[y], xr_t[y] = robust(target[y])
    yt_t = np.full(W_, np.nan)
    for x in cols:
        a, _ = robust(target[:, x])
        yt_t[x] = a
    sig = math.radians(3.5)
    for it in range(FIT_ITERS):
        P = c + D * r[:, None]
        uv, dep, _, _, _, _ = photo_lookup(P, D)
        P2 = c + D * (r + 0.001)[:, None]
        uv2, _ = C.project(P2)
        duv = (uv2 - uv) / 0.001                    # px per metre of radial growth
        src_i, src_dr = [], []
        res, res_at = [], []
        exi = np.where(ex > 0)[0]
        yy = np.round(uv[exi, 1]).astype(int)
        for y in range(int(rows.min()), int(rows.max()) + 1, 3):
            if np.isnan(xl_t[y]):
                continue
            sel = exi[np.abs(yy - y) <= 1]
            if len(sel) == 0:
                continue
            for side, tx in ((-1, xl_t[y]), (1, xr_t[y])):
                k = sel[np.argmax(uv[sel, 0] * side)]
                dx = (tx - uv[k, 0]) * side                # > 0: the shell must grow outward
                g = duv[k, 0] * side
                if g < 50 or abs(dx) > MAX_FIT_PX:         # barely moves the outline / not the same outline
                    continue
                res.append(abs(dx))
                res_at.append(f'row {y} {"left" if side < 0 else "right"}')
                src_i.append(k)
                src_dr.append(np.clip(dx / g, -FIT_STEP, FIT_STEP))
        xx = np.round(uv[exi, 0]).astype(int)
        for x in range(int(cols.min()), int(cols.max()) + 1, 3):
            sel = exi[np.abs(xx - x) <= 1]
            if len(sel) == 0 or np.isnan(yt_t[x]):
                continue
            k = sel[np.argmin(uv[sel, 1])]
            dy = (uv[k, 1] - yt_t[x])                       # > 0: the shell top is too low
            g = -duv[k, 1]
            if g < 50 or abs(dy) > MAX_FIT_PX:
                continue
            res.append(abs(dy))
            res_at.append(f'column {x} top')
            src_i.append(k)
            src_dr.append(np.clip(dy / g, -FIT_STEP, FIT_STEP))
        if not src_i:
            break
        src_i = np.array(src_i)
        src_dr = np.array(src_dr)
        # Shepard blend over the sphere (angular distance), fading to zero far from any source
        ang = np.arccos(np.clip(D @ D[src_i].T, -1, 1))            # (n, S)
        w = np.exp(-0.5 * (ang / sig) ** 2)
        field = (w @ src_dr) / (w.sum(1) + math.exp(-0.5 * 2.2 ** 2))
        r = np.where(room, np.clip(r + field, r_min_s, r_max), r)
        log(f'fit {it}: outline px mean {np.mean(res):.2f}, max {np.max(res):.1f} at {res_at[int(np.argmax(res))]} '
            f'({len(src_i)} sources)')
    r = np.where(np.isfinite(r), r, 0.1)
    r = smooth_field(r, E, 2, lam=0.35, mask=ex > 0)
    r = np.where(room, np.clip(r, r_min_s, r_max), r)
    r = corner_radius(r, D, c, r_head, r_min, E, Xh, src['sdf'])      # (the eyes' outer corners: onto the skin)

    # --- existence at the final radii, then again with the shell hiding itself
    ex, info = existence(r)
    Vd, Vr, Vsrc, Fm = clip_faces(F, ex, D, r)
    V0 = c + Vd * Vr[:, None]
    ps, ds = C.project(V0)
    zb_self = FT.zbuffer(ps[Fm], ds[Fm], C.IMG_W, C.IMG_H)
    ex, info = existence(r, zb_self)
    ex = smooth_field(ex, E, 1, lam=0.3)
    ex, n_pin = fill_pinholes(ex, E, room, info['vis'], info['uv'], zb_occ)
    if n_pin:
        log(f'existence: {n_pin} pinhole direction(s) filled (enclosed; only the background behind them)')
    build.debug = dict(D=D, F=F, r=r.copy(), ex=ex.copy(), r_min_s=r_min_s, r_max=r_max, room=room, cov=cov, r_env_f=r_env_f,
                       r_head=r_head, fill=fill, c=c, vis=info['vis'], s=info['s'], reach=info['reach'],
                       decide=info['decide'], facing=info['facing'], uv=info['uv'], s_h=s_h, vis_h=vis_h,
                       facing_h=facing_h, ear_pts=ear_pts, near_ear=info.get('near_ear', np.zeros(n, bool)), cap_hit=cap_hit)
    Vd, Vr, Vsrc, Fm = clip_faces(F, ex, D, r)
    # small islands dropped
    roots = _components(len(Vd), Fm)
    ur, cnts = np.unique(roots, return_counts=True)
    big = set(ur[cnts >= 150].tolist())
    Fm = Fm[np.array([rt in big for rt in roots])]
    used = np.unique(Fm)
    remap = np.full(len(Vd), -1)
    remap[used] = np.arange(len(used))
    V = c + Vd[used] * Vr[used][:, None]
    Fm = remap[Fm]
    # clearance to the hood measured to its nearest point (the radial limit alone let the shell come
    # within ~1 mm where the hood runs oblique; a deep breath moves the hood ~3 mm toward it)
    if bvh_hood is not None:
        from mathutils import Vector
        src_ij = Vsrc[used]
        ia = np.array([s_[0] for s_ in src_ij], int)
        ib = np.array([s_[1] for s_ in src_ij], int)
        tt = np.array([s_[2] for s_ in src_ij], float)
        rmin_v = np.nan_to_num((1 - tt) * r_min_s[ia] + tt * r_min_s[ib], nan=0.0)
        r_lo = np.maximum(rmin_v, Vr[used] - 0.03)
        for _ in range(4):
            moved = 0
            for i in range(len(V)):
                hit = bvh_hood.find_nearest(Vector(V[i]), HOOD_GAP)
                if hit[0] is None:
                    continue
                need = HOOD_GAP - hit[3] + 0.0003
                rr = np.linalg.norm(V[i] - c)
                rn = max(rr - need, r_lo[i])
                if rn < rr - 1e-6:
                    V[i] = c + (V[i] - c) / rr * rn
                    moved += 1
            if not moved:
                break
        # where the head leaves no room for that gap (the nape against the hood) the shell stops
        tight = np.zeros(len(V), bool)
        for i in range(len(V)):
            hit = bvh_hood.find_nearest(Vector(V[i]), HOOD_GAP)
            tight[i] = hit[0] is not None and hit[3] < 0.6 * HOOD_GAP
        if tight.any():
            Fm = Fm[~tight[Fm].any(1)]
            u2 = np.unique(Fm)
            rm2 = np.full(len(V), -1)
            rm2[u2] = np.arange(len(u2))
            V = V[u2]
            Fm = rm2[Fm]
            log(f'{int(tight.sum())} shell vertices too close to the hood: their faces dropped')
        # ... and the faces: the vertex clearance never sees the hood's rim behind the neck reaching up toward the
        # middle of a long face along the shell's lower edge (1.55 mm at rest, 0.33 mm at a sigh after the round-2
        # merge refitted the hood to the wider neck): those faces' corners move off the hood (PATCH_HOOD_GAP)
        V, mv, g0, nmv = off_hood(V, Fm, bvh_hood, Xhood)
        if nmv:
            log(f'shell faces near the hood: gap {g0 * 1000:.2f} mm -> {PATCH_HOOD_GAP * 1000:.1f} mm '
                f'({nmv} vertices, largest move {mv * 1000:.2f} mm)')
    # outward winding (radial)
    fn = np.cross(V[Fm[:, 1]] - V[Fm[:, 0]], V[Fm[:, 2]] - V[Fm[:, 0]])
    flip = np.sum(fn * (V[Fm].mean(1) - c), 1) < 0
    Fm[flip] = Fm[flip][:, ::-1]
    # drop degenerate slivers
    fn = np.cross(V[Fm[:, 1]] - V[Fm[:, 0]], V[Fm[:, 2]] - V[Fm[:, 0]])
    Fm = Fm[np.linalg.norm(fn, axis=1) > 1e-10]
    fn = np.cross(V[Fm[:, 1]] - V[Fm[:, 0]], V[Fm[:, 2]] - V[Fm[:, 0]])
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, Fm[:, k], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
    log(f'mesh: {len(V)} verts, {len(Fm)} tris, edge cut smoothly ({time.time() - t0:.1f}s)')
    # the edge over the photo's skin slides onto the skin along the photo camera's rays (edge_onto_skin); the bake
    # takes the photo's weights from the unmoved normals (vn0), the lighting from the moved ones
    vn0 = vn.copy()
    cap_bvh_ = _bvh([_mesh_world(cap)])[0] if (cap is not None and cap.type == 'MESH' and len(cap.data.polygons)) else None
    V_unmoved = V.copy()
    V, edge_moved = edge_onto_skin(V, Fm, src, bvh_head, zb_occ, cap_bvh_)
    side_moved = np.zeros(len(V))
    V_pre_side = V.copy()
    if SIDE_SLIDE:
        for a_, b_, *rest in (rng_ or []):
            Pe = Xh[int(a_):int(b_)]
            if len(Pe) and Pe[:, 0].mean() > c[0]:            # Kyle's left ear: the depth of its outermost photo columns
                uv_e, dep_e = C.project(Pe)
                rim = uv_e[:, 0] >= np.percentile(uv_e[:, 0], 90)
                SIDE_SLIDE_EAR_DEPTH['L'] = float(np.median(dep_e[rim]))
        V, side_moved = side_slide(V, Fm, src, bvh_head, zb_occ, cap_bvh_, bvh_hood)
    fn = np.cross(V[Fm[:, 1]] - V[Fm[:, 0]], V[Fm[:, 2]] - V[Fm[:, 0]])
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, Fm[:, k], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
    if SIDE_SLIDE and (side_moved > 0).any():
        # (the hair tucked in along the photo rays keeps the curtain's shading normals: its own face down and back, and
        # three.js lit its inner side through the flipped normal from the sky, a light grey streak over the ear top from the
        # front quarters; the bake and the exported custom normals agree)
        k_s = np.clip(side_moved, 0.0, 1.0)[:, None]
        vn = vn * (1.0 - k_s) + vn0 * k_s
        vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
    _dm = np.linalg.norm(V - V_unmoved, axis=1)
    log(f'edge onto the skin: {int((_dm > 1e-4).sum())} vertices slid back along the photo rays (mean '
        f'{1000 * float(_dm[_dm > 1e-4].mean()) if (_dm > 1e-4).any() else 0.0:.1f} mm, max {1000 * float(_dm.max()):.1f} mm)')
    # behind and below Kyle's right ear the shell follows the hood's folds: its shading normals are smoothed there
    # (RIGHT_NAPE; the bake's lighting and photo weights and the exported normals all use them)
    w_nape_v = nape_weight(V, c) if NAPE else np.zeros(len(V))
    if (w_nape_v > 0).any():
        vn_raw = vn
        vn = smooth_normals(vn, Fm, w_nape_v, RIGHT_NAPE_SMOOTH)
        vn0 = smooth_normals(vn0, Fm, w_nape_v, RIGHT_NAPE_SMOOTH)
        # the inner side the photo camera sees there lies in the shade of the neck, the jaw and the hood, which the
        # image-based light cannot know: its (flipped) normal faced up and forward into the sky (lit ~2-8x the curtain
        # above), so its photo-matched albedo came out dark and the same texels, the outside of the back hair, read as
        # a dark patch from behind (-130 deg). Its lighting normal faces the photo camera instead (irradiance ~1, the
        # subject light's calibration): the albedo stays hair-like from both sides. (Not vn0: the photo's weights and
        # the alpha regime keep the surface's own facing; turned, the photo's matte cut the curtain's inner side where
        # the photo shows the trees: holes from -90 and -130 deg)
        to_cam = C.CAM_CHAR - V
        to_cam /= np.maximum(np.linalg.norm(to_cam, axis=1, keepdims=True), 1e-12)
        k_in = (w_nape_v * C.smoothstep(0.0, -0.15, np.sum(vn * to_cam, 1)))[:, None]
        vn = vn * (1.0 - k_in) - to_cam * k_in
        vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
        turn = np.degrees(np.arccos(np.clip(np.sum(vn * vn_raw, 1), -1.0, 1.0)))
        log(f'right nape: {int((w_nape_v > 0.5).sum())} vertices, normals smoothed (turned by median '
            f'{float(np.median(turn[w_nape_v > 0.5])) if (w_nape_v > 0.5).any() else 0.0:.0f} deg, max {float(turn.max()):.0f})'
            + (f'; {int(((w_nape_v > 0.5) & (V[:, 0] > c[0])).sum())} of them behind the left ear (LEFT_NAPE)' if LEFT_NAPE else ''))

    # (the boundary distances and the UV layout from the shell before SIDE_SLIDE: tucked back along the photo rays, the
    # cylindrical UVs of its last mm stretched into coarse texels, a jagged matte at the photo framing)
    Vb = V_pre_side
    fn_b = np.cross(Vb[Fm[:, 1]] - Vb[Fm[:, 0]], Vb[Fm[:, 2]] - Vb[Fm[:, 0]])
    # distance to the open boundary (along mesh edges) for the strand ends
    Em = np.unique(np.sort(np.vstack([Fm[:, [0, 1]], Fm[:, [1, 2]], Fm[:, [2, 0]]]), 1), axis=0)
    ecount = {}
    for f in Fm:
        for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            key = (min(a, b), max(a, b))
            ecount[key] = ecount.get(key, 0) + 1
    bverts = np.unique(np.array([k for k, v in ecount.items() if v == 1]).ravel()) if ecount else np.array([], int)
    # strand ends only where the hair ends downward (nape, curtain tips, sideburns), not along the
    # sides of a narrow curtain: a boundary vertex whose outward direction (away from its neighbours)
    # points down
    nb_sum = np.zeros_like(Vb)
    nb_cnt = np.zeros(len(Vb))
    Em0 = np.vstack([Fm[:, [0, 1]], Fm[:, [1, 2]], Fm[:, [2, 0]]])
    np.add.at(nb_sum, Em0[:, 0], Vb[Em0[:, 1]]); np.add.at(nb_cnt, Em0[:, 0], 1)
    np.add.at(nb_sum, Em0[:, 1], Vb[Em0[:, 0]]); np.add.at(nb_cnt, Em0[:, 1], 1)
    outward = Vb - nb_sum / np.maximum(nb_cnt, 1)[:, None]
    outward /= np.maximum(np.linalg.norm(outward, axis=1, keepdims=True), 1e-12)
    lower = bverts[outward[bverts, 2] < -0.35] if len(bverts) else bverts
    elen = np.linalg.norm(Vb[Em[:, 0]] - Vb[Em[:, 1]], axis=1)

    def edge_dist(seeds):
        dist = np.full(len(Vb), np.inf)
        dist[seeds] = 0.0
        for _ in range(40):                                # Bellman-Ford sweeps (short range only)
            d0 = dist.copy()
            np.minimum.at(dist, Em[:, 0], dist[Em[:, 1]] + elen)
            np.minimum.at(dist, Em[:, 1], dist[Em[:, 0]] + elen)
            if np.allclose(np.nan_to_num(d0, posinf=9), np.nan_to_num(dist, posinf=9)):
                break
        return np.minimum(dist, 0.05)
    dist = edge_dist(lower)
    dist_any = edge_dist(bverts)
    dist_hem = edge_dist(hem_seeds(Vb, bverts, outward)) if EAR_HEM else dist

    # --- UVs: cylinder around the vertical axis through c, plus an orthographic top cap
    up = np.array([0.0, 0.0, 1.0])
    fcn = fn_b / np.maximum(np.linalg.norm(fn_b, axis=1, keepdims=True), 1e-12)
    is_cap = fcn @ up > 0.72
    z0, z1 = Vb[:, 2].min(), Vb[:, 2].max()
    phi_v = np.arctan2(Vb[:, 0] - c[0], -(Vb[:, 1] - c[1]))          # 0 = front (-Y)
    u_cyl = 0.5 + phi_v / (2 * math.pi)
    v_cyl = 0.02 + 0.70 * (Vb[:, 2] - z0) / max(z1 - z0, 1e-6)
    capv = np.unique(Fm[is_cap].ravel()) if is_cap.any() else np.array([], int)
    rcap = np.max(np.hypot(Vb[capv, 0] - c[0], Vb[capv, 1] - c[1])) if len(capv) else 0.1
    u_cap = 0.5 + (Vb[:, 0] - c[0]) / (2 * rcap) * 0.255
    v_cap = 0.8675 + (-(Vb[:, 1] - c[1])) / (2 * rcap) * 0.255
    loops_uv = np.zeros((len(Fm), 3, 2))
    for k in range(3):
        vi_ = Fm[:, k]
        loops_uv[:, k, 0] = np.where(is_cap, u_cap[vi_], u_cyl[vi_])
        loops_uv[:, k, 1] = np.where(is_cap, v_cap[vi_], v_cyl[vi_])
    seam = (~is_cap) & (loops_uv[:, :, 0].max(1) - loops_uv[:, :, 0].min(1) > 0.5)
    lu = loops_uv[:, :, 0]
    lu[seam] = np.where(lu[seam] < 0.5, lu[seam] + 1.0, lu[seam])

    # --- patches with their own UV islands (photo projection, in the atlas corners beside the top cap):
    # KM_HairCap's faces the photo camera sees in the gap between a curtain and the jaw move into the shell
    # (the cap showed there as flat, dark shards), and the hair falls over the ear tops (KM_Head's upper
    # ear, CLEAR_EAR out, down to the photo's hair edge: the matte draws the edge)
    n_mainF = len(Fm)
    ps, ds = C.project(V)
    zb_main = np.minimum(zb_occ, FT.zbuffer(ps[Fm], ds[Fm], C.IMG_W, C.IMG_H))
    # (each patch moves with what it came from: the cap's faces keep the cap's own neck share, the ear-top
    # hair takes the ear's)
    patch_list, cap_moved = [], np.zeros(0, int)
    cap_dropped = np.zeros(0, int)
    if cap is not None and cap.type == 'MESH' and len(cap.data.polygons):
        pc = cap_patch(cap, zb_main, src, drop_zone=(lambda P_: nape_weight(P_, c)) if NAPE else None)
        if pc is not None:
            cap_dropped = pc[4]
            if len(cap_dropped):
                log(f'right nape: {len(cap_dropped)} cap faces dropped (not moved into the shell)')
            pc = pc[:4] if len(pc[2]) else None
        if pc is not None and bvh_hood is not None:
            # the same face clearance from the hood (on the round-2 merge's geometry this patch is > 3.4 mm away and
            # nothing moves: it guards the patch if the hood or the cap moves)
            Vpc, mv, g0, nmv = off_hood(pc[0], pc[1], bvh_hood, Xhood)
            if nmv:
                log(f'cap faces moved into the shell: hood gap {g0 * 1000:.2f} mm -> {PATCH_HOOD_GAP * 1000:.1f} mm '
                    f'({nmv} vertices, largest move {mv * 1000:.2f} mm)')
            pc = (Vpc,) + tuple(pc[1:])
        if pc is not None:
            gi_c = {g.name: g.index for g in cap.vertex_groups}
            wcap = np.zeros(len(cap.data.vertices))
            if C.BONE_NECK in gi_c:
                for v in cap.data.vertices:
                    for g in v.groups:
                        if g.group == gi_c[C.BONE_NECK]:
                            wcap[v.index] = g.weight
            patch_list.append((pc[0], pc[1], wcap[pc[3]], True))          # (opaque like the cap: no strand ends)
            cap_moved = pc[2]
    y_back_sheet = None
    if EAR_BACK:
        eb = ear_back_curtain(Xh, Th, rng_, src, c, shell_px=ps)
        y_back_sheet = None if eb is None else eb[2]
        if eb is not None:
            Veb = eb[0]
            if bvh_hood is not None:
                Veb, mv, g0, nmv = off_hood(eb[0], eb[1], bvh_hood, Xhood)
                if nmv:
                    log(f'ear back curtain: hood gap {g0 * 1000:.2f} mm -> {PATCH_HOOD_GAP * 1000:.1f} mm ({nmv} vertices)')
            co_b, wh_b = HR.head_neck_weights(head)
            kd_b = KDTree(len(co_b))
            for i, p in enumerate(co_b):
                kd_b.insert(p, i)
            kd_b.balance()
            patch_list.append((Veb, eb[1], np.array([wh_b[kd_b.find(p)[1]] for p in Veb]), False))
    ep = ear_patch(Xh, Th, rng_, src)
    if ep is not None:
        co_h, wh_h = HR.head_neck_weights(head)
        kd_h = KDTree(len(co_h))
        for i, p in enumerate(co_h):
            kd_h.insert(p, i)
        kd_h.balance()
        patch_list.append((ep[0], ep[1], np.array([wh_h[kd_h.find(p)[1]] for p in ep[0]]), False))
    n_patchV = 0
    if patch_list:
        Vp_all, Fp_all, uv_all, wn_patch, opq_patch = patch_uvs(patch_list)
        n_patchV = len(Vp_all)
        base_i = len(V)
        V = np.vstack([V, Vp_all])
        Fm = np.vstack([Fm, Fp_all + base_i])
        fnp = np.cross(Vp_all[Fp_all[:, 1]] - Vp_all[Fp_all[:, 0]], Vp_all[Fp_all[:, 2]] - Vp_all[Fp_all[:, 0]])
        vnp = np.zeros_like(Vp_all)
        for k in range(3):
            np.add.at(vnp, Fp_all[:, k], fnp)
        vnp /= np.maximum(np.linalg.norm(vnp, axis=1, keepdims=True), 1e-12)
        vn = np.vstack([vn, vnp])
        vn0 = np.vstack([vn0, vnp])
        dp, dpa, dph = boundary_dists(Vp_all, Fp_all, hem=True)
        dp = np.where(opq_patch, 0.05, dp)
        dpa = np.where(opq_patch, 0.05, dpa)
        dph = np.where(opq_patch, 0.05, dph)
        dist = np.concatenate([dist, dp])
        dist_any = np.concatenate([dist_any, dpa])
        dist_hem = np.concatenate([dist_hem, dph])
        loops_uv = np.concatenate([loops_uv, uv_all], 0)
        seam = np.concatenate([seam, np.zeros(len(Fp_all), bool)])
        log(f'patches: {len(Fp_all)} tris ({len(cap_moved)} cap faces moved into the shell, '
            f'{0 if ep is None else len(ep[1])} ear-top tris); neck share max: cap faces '
            f'{max([float(p_[2].max()) for p_ in patch_list[:-1]] or [0.0]) if ep is not None else float(wn_patch.max()):.3f}, '
            f'ear tops {float(patch_list[-1][2].max()) if ep is not None else 0.0:.3f}')

    w_clr_v = np.zeros(len(V))
    clear_f = np.zeros(len(Fm), bool)
    if N1_CLEAR and 'L' in SIDE_SLIDE_EAR_DEPTH:
        n_vm_ = len(V) - n_patchV
        uv_c, dep_c = C.project(V[:n_vm_])
        ui_c = np.clip(uv_c[:, 0].astype(int), 0, C.IMG_W - 1)
        vi_c = np.clip(uv_c[:, 1].astype(int), 0, C.IMG_H - 1)
        front_c = dep_c <= zb_main[vi_c, ui_c] + 0.003
        w_c = (C.smoothstep(N1_CLEAR_X[0], N1_CLEAR_X[1], uv_c[:, 0]) * (1.0 - C.smoothstep(N1_CLEAR_X[2], N1_CLEAR_X[3], uv_c[:, 0]))
               * C.smoothstep(N1_CLEAR_ROWS[0], N1_CLEAR_ROWS[1], uv_c[:, 1])
               * C.smoothstep(N1_CLEAR_FRONT[0], N1_CLEAR_FRONT[1], SIDE_SLIDE_EAR_DEPTH['L'] - dep_c)
               * front_c * (V[:n_vm_, 0] > c[0]))
        w_clr_v[:n_vm_] = w_c
        clear_f = w_clr_v[Fm].mean(1) > 0.5
        log(f'N1 clear: {int((w_c > 0.5).sum())} vertices of the lock in front of Kyle\'s left ear, {int(clear_f.sum())} faces '
            f'hide nothing in the bake')

    # --- the inner side the idle envelope shows (INNER_LIGHT): a zone over the main shell where the shading normals are
    # smoothed and re-tilted (vn: the bake's light and the exported normals); vn_pre keeps which side the photo camera sees
    # and the photo albedo the unseen hair's colour is spread from as before
    n_v_main = len(V) - n_patchV
    vn_pre = vn.copy()
    w_inner_v = np.zeros(len(V))
    w_band_v = np.zeros(len(V))
    if INNER_LIGHT:
        # (the shell's faces the photo framing cuts away: seen by the photo camera where the photo shows no hair; they
        # hide nothing in the turned views)
        cen = V[Fm].mean(1)
        uv_f, dep_f = C.project(cen)
        ui_f = np.clip(uv_f[:, 0].astype(int), 0, C.IMG_W - 1)
        vi_f = np.clip(uv_f[:, 1].astype(int), 0, C.IMG_H - 1)
        a_f = np.mean([C.sample_bilinear(src['alpha'][..., None], C.project(V[Fm[:, k_]])[0])[:, 0] for k_ in range(3)]
                      + [C.sample_bilinear(src['alpha'][..., None], uv_f)[:, 0]], 0)
        cut_f = (dep_f <= zb_main[vi_f, ui_f] + 0.002) & (a_f < 0.5)
        # (and the hem's lock tips around the ears, EAR_HEM: the gaps between them show the inner side behind)
        if EAR_HEM and kd_e is not None:
            d_ev = np.array([kd_e.find(p_)[2] for p_ in V])
            hv = (dist_hem < INNER_HEM) & (d_ev < EAR_HEM_R[1])
            cut_f |= hv[Fm].all(1)
        cut_f |= clear_f
        pivot = C.skeleton(spec)[C.BONE_HEAD][0]
        seen_in, cnt_in = envelope_inner(V, Fm, vn, n_v_main, ~cut_f, Xh, Th, Xhood, Thood, pivot)
        Em_main = np.unique(np.sort(np.vstack([Fm[:n_mainF][:, [0, 1]], Fm[:n_mainF][:, [1, 2]],
                                               Fm[:n_mainF][:, [2, 0]]]), 1), axis=0)
        w_in = np.clip(3.0 * smooth_field(seen_in.astype(float), Em_main, INNER_SMOOTH, lam=0.5), 0.0, 1.0)
        w_in *= 1.0 - np.clip(w_nape_v, 0.0, 1.0)              # (RIGHT_NAPE keeps its own normals)
        w_in *= C.smoothstep(INNER_Z[0], INNER_Z[1], V[:n_v_main, 2])
        w_zone = w_in.copy()                                   # (the colour band's zone keeps the whole envelope)
        ref_ = getattr(build, 'inner_ref', None)
        if INNER_NEED is not None and ref_ is not None and len(ref_.get('R_in_v', [])) == len(V):
            # (r9b fix pass: only where the inner side rendered lighter than the hair's band without INNER_LIGHT (the
            # curtain flared out and down: its inside faced the sky) do the normals change; elsewhere the inside already
            # rendered dark and the tilt made it near-black (a flat black band between Kyle's right ear lock and his cheek))
            r_v = smooth_field(np.log(np.maximum(ref_['R_in_v'][:n_v_main], 1e-5)), Em_main, INNER_NEED_SMOOTH, lam=0.5)
            need = C.smoothstep(INNER_NEED[0], INNER_NEED[1], np.exp(r_v))
            if isinstance(getattr(build, 'debug', None), dict):
                build.debug.update(inner_need=need.copy(), inner_rin=np.exp(r_v), inner_w0=w_in.copy())
            w_in = w_in * need
            log(f'inner light: the normals change where the inside rendered above {INNER_NEED[0]}-{INNER_NEED[1]}: '
                f'{int((w_in > 0.5).sum())} of {int((w_zone > 0.5).sum())} zone vertices')
        elif INNER_NEED is not None and INNER_KEEP_PHOTO:
            C.degraded('hair_shell', 'INNER_NEED: no reference pass')
        vn_s = smooth_normals(vn[:n_v_main], Fm[:n_mainF], w_in, INNER_SMOOTH)
        # (the vertical component goes toward +INNER_TILT: the outside faces the sky a little, the inside the ground, as a
        # curtain's shaded inside does; where the photo camera sees the inner side it goes to 0 instead (the photo's colour
        # delit for the inside would light the outside up from behind))
        to_cam_v = C.CAM_CHAR - V[:n_v_main]
        to_cam_v /= np.maximum(np.linalg.norm(to_cam_v, axis=1, keepdims=True), 1e-12)
        uv_v, dep_v = C.project(V[:n_v_main])
        ui_v = np.clip(uv_v[:, 0].astype(int), 0, C.IMG_W - 1)
        vi_v = np.clip(uv_v[:, 1].astype(int), 0, C.IMG_H - 1)
        in_seen = ((dep_v <= zb_main[vi_v, ui_v] + 0.002) & (np.sum(vn[:n_v_main] * to_cam_v, 1) < 0.0)).astype(float)
        in_seen = np.clip(2.0 * smooth_field(in_seen, Em_main, 4, lam=0.5), 0.0, 1.0)
        out_seen = None
        if INNER_OUT_SEEN is not None:
            out_seen = ((dep_v <= zb_main[vi_v, ui_v] + 0.002)
                        * C.smoothstep(INNER_OUT_SEEN[0], INNER_OUT_SEEN[1], np.sum(vn[:n_v_main] * to_cam_v, 1)))
            out_seen = np.clip(1.5 * smooth_field(out_seen, Em_main, 2, lam=0.5), 0.0, 1.0)
        # (only where the curtain faces down and out, so its inside faced the sky: elsewhere the vertical component goes to 0)
        z_tgt = INNER_TILT * (1.0 - in_seen) * C.smoothstep(0.0, -0.3, vn[:n_v_main, 2])
        vn_s[:, 2] = vn_s[:, 2] + (z_tgt - vn_s[:, 2]) * INNER_FLAT * w_in
        vn_s /= np.maximum(np.linalg.norm(vn_s, axis=1, keepdims=True), 1e-12)
        if out_seen is not None and ((out_seen > 0) | (in_seen > 0)).any():
            # (where the photo camera sees the outside the normal turns by at most INNER_OUT_MAX: slerp back toward it)
            v0 = vn[:n_v_main] / np.maximum(np.linalg.norm(vn[:n_v_main], axis=1, keepdims=True), 1e-12)
            th = np.arccos(np.clip(np.sum(v0 * vn_s, 1), -1.0, 1.0))
            th_max = np.radians(np.minimum(180.0 + (INNER_OUT_MAX - 180.0) * out_seen,
                                           180.0 + (INNER_IN_MAX - 180.0) * in_seen))
            t_ = np.where(th > th_max, th_max / np.maximum(th, 1e-9), 1.0)
            big = th > 1e-4
            sin_th = np.where(big, np.sin(th), 1.0)
            a_ = np.where(big, np.sin((1.0 - t_) * th) / sin_th, 1.0 - t_)
            b_ = np.where(big, np.sin(t_ * th) / sin_th, t_)
            vn_s = v0 * a_[:, None] + vn_s * b_[:, None]
            vn_s /= np.maximum(np.linalg.norm(vn_s, axis=1, keepdims=True), 1e-12)
            log(f'inner light: {int(((th > th_max) & (out_seen > 0.5)).sum())} vertices whose outside the photo camera sees '
                f'turn by at most {INNER_OUT_MAX:.0f} deg (of {int((out_seen > 0.5).sum())}), '
                f'{int(((th > th_max) & (in_seen > 0.5)).sum())} whose inside it sees by at most {INNER_IN_MAX:.0f} deg '
                f'(of {int((in_seen > 0.5).sum())})')
        vn[:n_v_main] = vn_s
        w_inner_v[:n_v_main] = w_in
        # (the colour band only right where the envelope shows the inner side: the same texels are the outside of the side
        # hair the side views see; over the whole zone it darkened the left side hair from the side by ~5 levels)
        w_band = np.clip(INNER_BAND_SPREAD[1] * smooth_field(seen_in.astype(float), Em_main, INNER_BAND_SPREAD[0], lam=0.5), 0.0, 1.0)
        w_band *= (1.0 - np.clip(w_nape_v, 0.0, 1.0)) * C.smoothstep(INNER_Z[0], INNER_Z[1], V[:n_v_main, 2])
        w_band_v[:n_v_main] = w_band
        if isinstance(getattr(build, 'debug', None), dict):
            build.debug.update(inner_V=V[:n_v_main].copy(), inner_seen=seen_in, inner_w=w_in, inner_vn_pre=vn_pre[:n_v_main],
                               inner_cut_f=cut_f)
        log(f'inner light: {int(seen_in.sum())} vertices whose inner side the idle envelope shows (per view {cnt_in}; '
            f'{int(cut_f.sum())} faces cut by the photo framing or in the ear hem\'s tips hide nothing), zone {int((w_in > 0.5).sum())} vertices')

    # --- bake
    tri_uvpix = np.stack([loops_uv[..., 0] * TEX, (1.0 - loops_uv[..., 1]) * TEX], -1)
    tri_P = V[Fm]
    V_pre_all = np.vstack([V_pre_side, V[len(V_pre_side):]])      # (the patches as they are)
    tri_P0 = V_pre_all[Fm]
    tri_N = vn[Fm]
    tri_N0 = vn0[Fm]
    tri_Np = vn_pre[Fm]
    patch_v = np.zeros(len(V))
    patch_v[n_v_main:] = 1.0                       # 1: the hair over the ear tops, 2: the cap's faces (opaque)
    if n_patchV:
        patch_v[n_v_main:] += np.asarray(opq_patch, float)
    # (the ear hem's zone per vertex: near the pinna, not far below the lobe)
    ear_v = np.zeros(len(V))
    ear_vc = np.zeros(len(V))                      # (the colour's zone: down to the hood as well)
    if kd_e is not None:
        near_ = [kd_e.find(p) for p in V]
        d_e = np.array([h[2] for h in near_])
        z_lobe = np.array([ear_pts[h[1], 2] for h in near_])
        for a_, b_, *rest in (rng_ or []):            # each ear's lowest point (2nd percentile)
            Pe = Xh[int(a_):int(b_)]
            if len(Pe):
                on = np.sign(V[:, 0] - c[0]) == np.sign(Pe[:, 0].mean() - c[0])
                z_lobe = np.where(on, np.percentile(Pe[:, 2], 2), z_lobe)
        ear_vc = C.smoothstep(EAR_HEM_R[1], EAR_HEM_R[0], d_e)
        ear_v = ear_vc * C.smoothstep(z_lobe - EAR_HEM_BELOW[0], z_lobe - EAR_HEM_BELOW[1], V[:, 2])
    side_v = np.concatenate([side_moved, np.zeros(len(V) - len(side_moved))])     # (SIDE_SLIDE; 0 on the patches)
    d_hood_v = np.full(len(V), 1.0)
    if INNER_LIGHT and bvh_hood is not None:
        from mathutils import Vector
        for i in np.nonzero((w_inner_v > 0) | (w_band_v > 0))[0]:
            h_ = bvh_hood.find_nearest(Vector(V[i]), 0.05)
            if h_[0] is not None:
                d_hood_v[i] = h_[3]
    tri_D = np.stack([dist[Fm], dist_any[Fm], patch_v[Fm], ear_v[Fm], dist_hem[Fm], ear_vc[Fm], side_v[Fm],
                      w_band_v[Fm], d_hood_v[Fm], w_clr_v[Fm]], -1)
    # seam triangles also rasterised one texture-width to the left (u wraps)
    sh = tri_uvpix[seam].copy(); sh[..., 0] -= TEX
    tri_uvpix = np.vstack([tri_uvpix, sh])
    tri_P = np.vstack([tri_P, tri_P[seam]])
    tri_P0 = np.vstack([tri_P0, tri_P0[seam]])
    tri_N = np.vstack([tri_N, tri_N[seam]])
    tri_N0 = np.vstack([tri_N0, tri_N0[seam]])
    tri_Np = np.vstack([tri_Np, tri_Np[seam]])
    tri_D = np.vstack([tri_D, tri_D[seam]])
    cov_t, (Pt, Nt, Dt, Nt0, Pt0, Ntp), tid = FT.rasterize(tri_uvpix, [tri_P, tri_N, tri_D, tri_N0, tri_P0, tri_Np], TEX)
    Nt /= np.maximum(np.linalg.norm(Nt, axis=2, keepdims=True), 1e-12)
    Nt0 /= np.maximum(np.linalg.norm(Nt0, axis=2, keepdims=True), 1e-12)
    Ntp /= np.maximum(np.linalg.norm(Ntp, axis=2, keepdims=True), 1e-12)
    idx = np.where(cov_t)
    Pc, Nc, Dc, Dany = Pt[idx], Nt[idx], Dt[idx][:, 0], Dt[idx][:, 1]
    on_patch = Dt[idx][:, 2] > 0.5
    log(f'uv raster: {len(Pc)} texels ({time.time() - t0:.1f}s)')
    # visibility includes the shell itself (its back half hides behind its front)
    ps, ds = C.project(V)
    zb_self = FT.zbuffer(ps[Fm[~clear_f]], ds[Fm[~clear_f]], C.IMG_W, C.IMG_H)      # (N1_CLEAR's faces hide nothing)
    zb = np.minimum(zb_occ, zb_self)
    zb_full = np.minimum(zb_occ, FT.zbuffer(ps[Fm], ds[Fm], C.IMG_W, C.IMG_H)) if clear_f.any() else zb
    uvp, depp = C.project(Pc)
    view = C.CAM_CHAR - Pc
    view /= np.linalg.norm(view, axis=1, keepdims=True)
    # (facing: the photo's weights from the shell as the existence cut it, before its edge slid onto the skin;
    # the side the camera sees and the delighting from the moved shell three.js renders)
    fac_m = np.sum(Ntp[idx] * view, 1)          # (INNER_LIGHT: the side the photo camera sees from the shell's own normals)
    fac = np.sum(Nt0[idx] * view, 1)
    fa = np.abs(fac)
    inside = (uvp[:, 0] >= 1) & (uvp[:, 0] < C.IMG_W - 1) & (uvp[:, 1] >= 1) & (uvp[:, 1] < C.IMG_H - 1)
    uix = np.clip(uvp[:, 0].astype(int), 0, C.IMG_W - 1)
    viy = np.clip(uvp[:, 1].astype(int), 0, C.IMG_H - 1)
    # the hair over the ear tops (the ear patch) lies under the main shell's edge, which the photo's skin makes
    # transparent there: the photo camera sees the patch through it, so the patch's own visibility ignores the main
    # shell (as hidden, it took the unseen hair's dark colour and strand ends: dark specks at the ear tops)
    on_ear_patch = on_patch & (Dt[idx][:, 2] < 1.5)
    zb_t = zb[viy, uix]
    if on_ear_patch.any() and len(Fm) > n_mainF:
        zb_pat = np.minimum(zb_occ, FT.zbuffer(ps[Fm[n_mainF:]], ds[Fm[n_mainF:]], C.IMG_W, C.IMG_H))
        zb_t = np.where(on_ear_patch, zb_pat[viy, uix], zb_t)
    # (the front-most layer: the photo's own hair-to-skin ramp is drawn on it alone, see is_edge)
    slid_t = Dt[idx][:, 6] > 0.0
    if SIDE_SLIDE and slid_t.any():
        # (the tucked-in hair, SIDE_SLIDE: classified for the photo framing as before the slide; the z-buffer takes every
        # layer as opaque, and tucked back it fell behind transparent parts of other layers: the unseen hair's lock ends
        # cut notches into the photo's edge at the photo framing)
        ps0, ds0 = C.project(V_pre_all)
        zb0 = np.minimum(zb_occ, FT.zbuffer(ps0[Fm], ds0[Fm], C.IMG_W, C.IMG_H))
        uvp0, depp0 = C.project(Pt0[idx][slid_t])
        ui0 = np.clip(uvp0[:, 0].astype(int), 0, C.IMG_W - 1)
        vi0 = np.clip(uvp0[:, 1].astype(int), 0, C.IMG_H - 1)
        depp = depp.copy()
        zb_t = zb_t.copy()
        depp[slid_t] = depp0
        zb_t[slid_t] = zb0[vi0, ui0]
    visible0 = inside & (depp <= zb_t + 0.0015)
    # over the ear tops, where the photo shows skin next to the hair the front layer is transparent: the layers behind it
    # are seen too (EAR_SEE_THROUGH; only the head and the hood hide them there)
    see_thr = np.zeros(len(Pc), bool)
    if EAR_HEM and EAR_SEE_THROUGH:
        a_px = C.sample_bilinear(src['alpha'][..., None], uvp)[:, 0]
        see_thr = ((Dt[idx][:, 3] > 0) & src['matte_zone'][viy, uix] & (a_px < EAR_SEE_THROUGH)
                   & ~(C.sample_bilinear(src['part'].astype(float)[..., None], uvp)[:, 0] > 0.5))
        # (over the ear tops only, where the hair falls over the ear: above EAR_PATCH_LOW of each ear's height; by the
        # lobes the curtain behind the jaw seen through the front layer took the photo's partial matte: holes from the
        # front quarter)
        up_ok = np.zeros(len(Pc), bool)
        for a_, b_, *rest in (rng_ or []):
            Pe = Xh[int(a_):int(b_)]
            if len(Pe):
                z_top_, z_bot_ = np.percentile(Pe[:, 2], 98), np.percentile(Pe[:, 2], 2)
                on_ = np.sign(Pc[:, 0] - c[0]) == np.sign(Pe[:, 0].mean() - c[0])
                up_ok |= on_ & (Pc[:, 2] > z_bot_ + EAR_PATCH_LOW * (z_top_ - z_bot_))
        see_thr &= up_ok
        zb_t = np.where(see_thr, zb_occ[viy, uix], zb_t)
    visible = inside & (depp <= zb_t + 0.0015)
    n_st = int((visible & ~visible0).sum())
    # (N1_CLEAR: what the photo camera sees only through the cleared lock carries the photo there, face-on or not)
    n1_seen = visible & (depp > zb_full[viy, uix] + 0.0015) & ~on_patch & ~see_thr & bool(clear_f.any())
    # (seen or nearly: the per-texel depth test misses texels the camera grazes at the curtains' lower ends, and
    # the off-axis strand ends must never cut what the photo camera sees)
    visible_loose = inside & (depp <= zb_t + VIS_LOOSE)
    # the ear hem's zone and its regime weights (EAR_HEM): how much the photo framing depends on a texel there (seen by
    # the photo camera with a slope-scaled depth tolerance, face-on enough), smoothed over the atlas
    w_ez = np.clip(Dt[idx][:, 3], 0.0, 1.0) if EAR_HEM else np.zeros(len(Pc))
    w_ezc = np.clip(Dt[idx][:, 5], 0.0, 1.0) if EAR_HEM else np.zeros(len(Pc))
    p_ph = np.ones(len(Pc))
    p_col = np.ones(len(Pc))
    vis_b = visible.astype(float)
    if (w_ezc > 0).any():
        slope = np.sqrt(np.clip(1.0 - fa ** 2, 0.0, 1.0)) / np.maximum(fa, 0.03)
        tol = 0.0015 + EAR_HEM_SLOPE_PX * depp / C.CAM_F_PX * slope
        vis_s = inside * (1.0 - C.smoothstep(tol, 2.0 * tol, depp - zb_t))
        cw = np.maximum(C.gaussian_blur(cov_t.astype(float), EAR_HEM_BLUR), 1e-6)
        img_ = np.zeros((TEX, TEX))
        img_[idx] = vis_s * C.smoothstep(EAR_HEM_FACING[0], EAR_HEM_FACING[1], fa)
        p_ph = np.where(w_ez > 0, np.clip((C.gaussian_blur(img_, EAR_HEM_BLUR) / cw)[idx], 0.0, 1.0), 1.0)
        img_[idx] = vis_s * C.smoothstep(EAR_HEM_COLOUR[0], EAR_HEM_COLOUR[1], fa)
        p_col = np.where(w_ezc > 0, np.clip((C.gaussian_blur(img_, EAR_HEM_BLUR) / cw)[idx], 0.0, 1.0), 1.0)
        img_[idx] = vis_s
        vis_b = np.where(w_ez > 0, np.clip((C.gaussian_blur(img_, EAR_HEM_BLUR) / cw)[idx], 0.0, 1.0), vis_b)
    # (there the texels the photo camera only grazes take the synthesized hair's colour too: the photo's colour
    # stretched across them showed as light streaks)
    g_ez = w_ezc * (1.0 - p_col)
    # the camera may see either side of the (double-sided) shell: three.js lights the side it sees
    # with the normal flipped toward the viewer
    Nv = np.where((fac_m >= 0)[:, None], Nc, -Nc)
    # the inner side the camera sees (the back hair beside the neck) is seen nowhere else face-on: it
    # keeps the photo's detail at grazing angles too
    # at the crown the camera grazes the hair along its flow (the photo's streaks run with the strands): the
    # sharp photo reaches further toward grazing there (no smeared top)
    w_cr = C.smoothstep(CROWN_ROWS[1], CROWN_ROWS[0], uvp[:, 1])
    s_lo = SHARP_LO + (SHARP_CROWN[0] - SHARP_LO) * w_cr
    s_hi = SHARP_HI + (SHARP_CROWN[1] - SHARP_HI) * w_cr
    w_sharp = np.where(fac < 0, C.smoothstep(BLUR_LO, BLUR_HI, fa), C.smoothstep(s_lo, s_hi, fa)) * visible
    w_blur = np.maximum(C.smoothstep(BLUR_LO, BLUR_HI, fa) * visible, w_sharp)
    # Off-axis views see the texels the photo camera only grazed face-on: the photo's colour stretched across
    # them showed as smears, blobs and a pink patch on the crown. g_free: 1 where the photo framing does not depend
    # on a texel (unseen, or grazed: |cos| < UNSEEN_FACING), 0 where it does; there the unseen hair takes over
    unseen_fa = UNSEEN_FACING[0] + (UNSEEN_FACING[1] - UNSEEN_FACING[0]) * w_cr
    g_free = np.where(visible, 1.0 - C.smoothstep(0.0, unseen_fa, fa), 1.0)
    g_free = np.maximum(g_free, g_ez)
    w_sharp = w_sharp * (1.0 - g_free)
    w_blur = w_blur * (1.0 - g_free)
    if n1_seen.any():
        g_free = np.where(n1_seen, 0.0, g_free)
        w_sharp = np.where(n1_seen, 1.0, w_sharp)
        w_blur = np.where(n1_seen, 1.0, w_blur)
        log(f'N1 clear: {int(n1_seen.sum())} texels behind the cleared lock carry the photo')
    near_skin = src['skin_zone'][viy, uix] & visible
    # the photo's matte decides wherever the camera sees the shell over the photo's hair or next to
    # Kyle's skin (fringe, part, ears, temples: no strand-end teeth over an ear at the photo
    # framing); beyond the outline over the background only where it saw the shell face-on (at
    # grazing angles the shell's side would be cut wherever its outline is a few px off: side holes)
    in_matte = src['matte_zone'][viy, uix] & visible
    w_alpha = np.maximum(C.smoothstep(ALPHA_LO, ALPHA_HI, fa), in_matte.astype(float)) * visible
    col = C.sample_bilinear(src['col'], uvp)
    colb = C.sample_bilinear(src['col_blur'], uvp)
    a_ph = C.sample_bilinear(src['alpha'][..., None], uvp)[:, 0]
    coef = FT.environment_irradiance_sh() * np.array(C.SUBJECT_GAIN)[None, :]
    Ev = np.maximum(FT.irradiance(coef, Nv), E_FLOOR)
    amax = np.array(ALB_MAX)[None, :]
    # the part's texels carry the photo's skin there (no hair albedo limit; never spread elsewhere), and
    # so do the texels the camera sees where the hair meets the skin (fringe tips, temples, cheeks, ear
    # tops): the photo itself, its soft hair-to-skin ramp included, opaque down to the matte's EDGE_CUT
    is_part = visible & (C.sample_bilinear(src['part'].astype(float)[..., None], uvp)[:, 0] > 0.5)
    is_edge = (visible0 & (fac > 0) & ~is_part
               & (C.sample_bilinear(src['edge_photo'].astype(float)[..., None], uvp)[:, 0] > 0.5))
    # (where the hair tucks in along the photo rays, SIDE_SLIDE, the photo's ramp stretched along them showed as light
    # streaks over the cheek from the side: the hair's own colour, cut at the matte's 0.5)
    is_edge0 = is_edge.copy()                   # (its alpha stays the edge's: opaque down to EDGE_CUT, as at the photo framing)
    is_edge &= Dt[idx][:, 6] < SIDE_SLIDE_EDGE_W
    is_photo = is_part | is_edge
    col = np.where(is_edge[:, None], C.sample_bilinear(src['photo'], uvp), col)
    colb = np.where(is_edge[:, None], col, colb)
    amax_t = np.where(is_photo[:, None], 1.0, amax)
    alb = np.minimum(np.clip(C.srgb_to_linear(col) / Ev, 0.0, None), amax_t)
    # (INNER_LIGHT: the photo hair's statistics and the colour spread into the unseen hair come from the albedo delit with
    # the shell's own normals, as before: the zone's new light would shift the unseen hair around it)
    alb_s = alb
    if INNER_LIGHT and (Dt[idx][:, 7] > 0).any():
        Nv_p = np.where((fac_m >= 0)[:, None], Ntp[idx], -Ntp[idx])
        alb_s = np.minimum(np.clip(C.srgb_to_linear(col) / np.maximum(FT.irradiance(coef, Nv_p), E_FLOOR), 0.0, None), amax_t)
    albb = np.minimum(np.clip(C.srgb_to_linear(colb) / Ev, 0.0, None), amax_t)
    # (the photo's own hair-to-skin ramp too, but only where the photo camera grazes it within the ear hem's zone: at the
    # photo framing those texels are edge-on, off-axis they showed as light wedges behind the ears)
    w_sharp = np.where(is_photo, 1.0 - w_ez * (1.0 - p_ph), w_sharp)
    # where the photo's hair is mixed with what is behind it (thin outer strands over the sky, the hill,
    # the trees and the house) the shell synthesizes the dense side hair instead (photo_trust)
    trust = np.where(visible & ~is_photo, C.sample_bilinear(src['trust'][..., None], uvp)[:, 0], 1.0)
    trust = 1.0 - (1.0 - trust) * np.where(is_photo, 1.0, 1.0 - g_free)     # (not where only grazed)
    trust = np.where(n1_seen, 1.0, trust)
    good = (w_sharp > 0.7) & ~is_photo & (trust > 0.7) & ~n1_seen     # (N1_CLEAR's carriers: not a source)
    med = np.median(alb_s[good], 0) if good.any() else np.array([0.02, 0.012, 0.014])
    # the dense side hair (beside the band, below the temples), per side (Kyle's left side hair is darker):
    # the synthesized band's colour, contrast and ceiling
    side = good & visible & (fac > 0) & (C.sample_bilinear(src['dense_side'].astype(float)[..., None], uvp)[:, 0] > 0.5)
    right_px = uvp[:, 0] < MID_X
    band_stats = []
    for sel_side in (side & right_px, side & ~right_px):
        a_s = alb_s[sel_side] if sel_side.sum() > 200 else alb_s[good]
        l_s = a_s @ LUM
        ll = np.log(np.maximum(l_s, 1e-5))
        sd = float(np.clip(np.std(ll[np.abs(ll - np.median(ll)) < 3 * np.std(ll)]), 0.15, 0.9))
        band_stats.append((np.median(a_s, 0), sd, float(np.percentile(l_s, BAND_CAP_PCT))))
    log(f'photo hair albedo median (linear) {np.round(med, 4)}; {int(good.sum())} texels from the photo '
        f'({int((visible & (fac < 0)).sum())} seen from inside); dense side hair (Kyle\'s right / left) '
        f'{np.round(band_stats[0][0], 4)} / {np.round(band_stats[1][0], 4)}, log-lum sd {band_stats[0][1]:.2f} / '
        f'{band_stats[1][1]:.2f}; synthesized where the photo is mixed with the background: '
        f'{int((visible & (trust < 0.5)).sum())} texels; photo edge texels {int(is_edge.sum())}')

    # the photo's hair (as lit facing the camera) spread over the unseen parts: pushed out of the
    # seen region, pulled halfway to its median (a long extrapolation should not drift)
    A = np.zeros((TEX, TEX, 3))
    Wt = np.zeros((TEX, TEX))
    A[idx] = alb_s
    # (from texels the camera saw face-on: the grazed rim of the top, mixed with the pink sky, tinted the crown)
    Wt[idx] = np.where(is_photo | (fa < PUSH_FACING) | n1_seen, 0.0, w_sharp * trust)
    near = FT.push_pull(np.where((Wt > 0.5)[..., None], A, 0.0), np.where(Wt > 0.5, 1.0, 0.0))
    base = np.minimum(0.5 * near + 0.5 * med[None, None, :], amax[None])
    # strand texture: azimuth about the crown axis (strands radiate from it)
    crown = V[np.argmax(V[:, 2])]
    phi_c = np.arctan2(Pc[:, 0] - crown[0], -(Pc[:, 1] - crown[1]))
    s_c = np.linalg.norm(Pc - crown, axis=1)
    rho_c = np.hypot(Pc[:, 0] - crown[0], Pc[:, 1] - crown[1])
    nz = strand_noise(phi_c, s_c)
    lum_ph = alb_s[good] @ np.array([0.2126, 0.7152, 0.0722]) if good.any() else np.array([0.02])
    spread0 = float(np.clip(np.std(np.log(np.maximum(lum_ph, 1e-4))), 0.25, 0.9))
    # the strands converge on the crown: no contrast there (else a dark whorl / starburst)
    spread = spread0 * C.smoothstep(CROWN_CALM[0], CROWN_CALM[1], s_c)
    detail = np.exp((nz - 0.5)[:, None] * 2.2 * np.atleast_1d(spread)[:, None])
    # Off-axis the photo camera never saw this hair (g_free): locks (lock_field) instead of fine regular stripes, a
    # calm, twisting whorl at the crown (where the photo framing depends on the texel the strands stay as tuned)
    clump, fine, calm = lock_field(phi_c, s_c, rho_c)
    lg = spread0 * calm * (LOCK_CONTRAST[0] * (clump - 0.5) + LOCK_CONTRAST[1] * (fine - 0.5))
    # r8: depth on the unseen hair: darker undercoat in the gaps between the locks (LOCK_CONTRAST), a warm / cool shift per lock
    # (LOCK_HUE), and a soft sheen band that follows the skull's curvature (SHEEN_*; the strands catch it)
    dl = np.exp(np.log(detail[:, 0]) * (1.0 - g_free) + lg * g_free)
    el_c = np.arcsin(np.clip((Pc[:, 2] - c[2]) / np.maximum(np.linalg.norm(Pc - c, axis=1), 1e-6), -1.0, 1.0))
    band_s = np.exp(-0.5 * ((np.degrees(el_c) - SHEEN_EL) / SHEEN_W) ** 2)
    sheen = 1.0 + SHEEN_AMP * band_s * (0.35 + 1.3 * clump) * (0.6 + 0.8 * fine) * g_free * calm
    hue = (clump - 0.5) * LOCK_HUE * g_free * calm
    detail = (dl * sheen * (1.0 + (LOCK_MEAN_FIX - 1.0) * g_free * calm))[:, None] * np.stack([1.0 + hue, np.ones_like(hue), 1.0 - hue], 1)
    # unseen hair renders as the photo's hair under the subject light, a little lighter where more
    # sky reaches it and darker underneath (lum(E)^gamma), with the photo's hue: the environment's
    # tinted side / ground light (green-gold, dim warm ground) is divided out per channel
    En = FT.irradiance(coef, Nc)
    lumE = En @ np.array([0.2126, 0.7152, 0.0722])
    # (never divided by less than E_FLOOR: hair facing down stays dark and warm, and the same texel
    # seen from the other side, lit by the sky, does not light up)
    # (around the crown the photo's nearest face-on hair is the fringe's sunlit top: its reddish sheen spread into a
    # lighter red patch there; the crown takes the photo hair's median instead)
    w_med = (C.smoothstep(CROWN_MEDIAN[1], CROWN_MEDIAN[0], s_c) * ~visible)[:, None]     # (not what the photo camera sees)
    base_t = base[idx] * (1.0 - w_med) + np.minimum(med, amax[0])[None, :] * w_med
    synth = base_t * (np.maximum(lumE, 1e-3) ** UNSEEN_GAMMA)[:, None] / np.maximum(En, E_FLOOR)
    synth = np.minimum(synth, amax)
    mid = albb * w_blur[:, None] + synth * (1 - w_blur[:, None])
    out_col = alb * w_sharp[:, None] + mid * detail * (1 - w_sharp[:, None])
    if SIDE_SLIDE:
        # (the tucked-in hair, SIDE_SLIDE: the photo's colour there is the hair's edge against the skin, reddish; stretched
        # along the photo rays it showed as a warm streak over the ear top from the side: the synthesized hair instead)
        k_sl = C.smoothstep(SIDE_SLIDE_EDGE_W, min(SIDE_SLIDE_EDGE_W + 0.3, 1.0), Dt[idx][:, 6])[:, None]
        out_col = out_col * (1.0 - k_sl) + synth * detail * k_sl
    # the synthesized dense side hair: its median colour with strands along the flow, never lighter than
    # its p75 (no light rim, no background hue)
    d_o = C.sample_bilinear(src['d_out'][..., None], uvp)[:, 0]
    nzb = strand_noise_px(d_o + np.where(uvp[:, 0] < MID_X, 0.0, 700.0), uvp[:, 1])
    vb = visible & (trust < 0.99)
    zb_ = (nzb - (nzb[vb].mean() if vb.any() else 0.5)) / max(float(nzb[vb].std()) if vb.any() else 0.12, 1e-3)
    (m_r, sd_r, cap_r), (m_l, sd_l, cap_l) = band_stats
    m_b = np.where(right_px[:, None], m_r[None, :], m_l[None, :])
    band = BAND_GAIN * m_b * np.exp(np.where(right_px, sd_r, sd_l) * zb_)[:, None]
    lb = band @ LUM
    band *= (np.minimum(lb, np.where(right_px, cap_r, cap_l)) / np.maximum(lb, 1e-9))[:, None]
    # (behind and below Kyle's right ear, RIGHT_NAPE: the inner side the photo camera sees takes the photo's own hair
    # colour, delit with its own smoothed light, not the band's albedo; only in this blend: the medians, the band's
    # statistics and the colour pushed into the unseen hair stay as they were)
    trust_b = trust
    if NAPE:
        # (only where the photo camera sees the inner side face-on enough: the texels it grazes keep the band, or the
        # photo's colour stretched across them showed as smears from behind, -130 deg)
        w_nape_t = ((nape_weight(Pc, c) if LEFT_NAPE_PHOTO_COLOUR else (right_nape_weight(Pc, c) if RIGHT_NAPE else np.zeros(len(Pc))))
                    * (visible & (fac_m < 0) & ~on_patch)
                    * C.smoothstep(RIGHT_NAPE_FACING[0], RIGHT_NAPE_FACING[1], fa))
        trust_b = trust + (1.0 - trust) * w_nape_t
        log(f'right nape: {int((w_nape_t > 0.5).sum())} inner-side texels take the photo\'s hair colour'
            + (f' ({int(((w_nape_t > 0.5) & (Pc[:, 0] > c[0])).sum())} behind the left ear, LEFT_NAPE)' if LEFT_NAPE else ''))
    out_col = out_col * trust_b[:, None] + band * (1.0 - trust_b[:, None])
    on_sheet = np.zeros(len(Pc), bool)
    if EAR_BACK and y_back_sheet is not None:
        # (the sheet behind Kyle's right ear: its top takes the band's colour of the front layer above it, fading to
        # its own by EAR_BACK_BAND[1])
        on_sheet = on_patch & (np.abs(Pc[:, 1] - y_back_sheet) < 0.0008) & (Pc[:, 0] < c[0] - 0.05)
        w_sb = on_sheet * (1.0 - C.smoothstep(EAR_BACK_BAND[0], EAR_BACK_BAND[1], uvp[:, 1]))
        # (as it renders there: the band's albedo under the front layer's light just above the cut, which faces down
        # and out, ~3x dimmer than the sheet facing the photo camera)
        ref = (~on_patch & visible & (fac_m > 0) & (Pc[:, 0] < c[0] - 0.05) & (uvp[:, 0] > EAR_BACK_REF[0])
               & (uvp[:, 0] < EAR_BACK_REF[1]) & (uvp[:, 1] > EAR_BACK_REF[2]) & (uvp[:, 1] < EAR_BACK_REF[3]))
        E_ref = float(np.median(lumE[ref])) if ref.sum() > 50 else 1.0
        k_e = np.clip(E_ref / np.maximum(lumE, 1e-3), 0.1, 1.0)[:, None]
        out_col = out_col * (1.0 - w_sb[:, None]) + band * k_e * w_sb[:, None]
        log(f'ear back curtain: {int(on_sheet.sum())} texels, {int((w_sb > 0.5).sum())} take the band above '
            f'(its light there {E_ref:.2f} from {int(ref.sum())} texels; the sheet\'s median '
            f'{float(np.median(lumE[on_sheet])) if on_sheet.any() else 0.0:.2f})')
    out_col = np.minimum(out_col, amax_t)
    # where the camera saw the shell's inner side (the back hair seen beside the neck: semi-transparent
    # ends against a light background) the same texels are the outer side of the back hair: they may
    # not render lighter than the photo's hair from outside (they showed as light blotches from behind)
    inner = visible & (fac < 0)
    cap_out = 1.6 * med[None, :] * (np.maximum(lumE, 1e-3) ** UNSEEN_GAMMA)[:, None] / np.maximum(En, E_FLOOR)
    out_col = np.where(inner[:, None], np.minimum(out_col, cap_out), out_col)
    w_inner_t = np.zeros(len(Pc))
    if INNER_LIGHT and (Dt[idx][:, 7] > 0).any():
        # (INNER_LIGHT: the inner side the envelope shows, where the photo framing does not depend on the texel, renders
        # inside the hair's band under its own light: three.js lights a back face with the flipped normal)
        w_inner_t = Dt[idx][:, 7] * g_free ** 2 * ~on_patch * ~is_photo
        E_back = FT.irradiance(coef, -Nc)
        r_in = np.maximum((out_col * E_back) @ LUM, 1e-6)
        zone_ = (w_inner_t > 0.01).astype(float)

        def atlas_mean(v):
            img_a = np.zeros((TEX, TEX)); img_w = np.zeros((TEX, TEX))
            img_a[idx] = v * zone_; img_w[idx] = zone_
            return (C.gaussian_blur(img_a, 6.0)[idx] / np.maximum(C.gaussian_blur(img_w, 6.0)[idx], 1e-6))
        lm = np.exp(atlas_mean(np.log(r_in)))
        # (f_out: the outside's render with the new normals over its render with the shell's own (the unseen hair's albedo
        # follows its light as lum(E)^UNSEEN_GAMMA / E))
        f_out = (np.maximum(FT.irradiance(coef, Nc) @ LUM, 1e-3)
                 / np.maximum(FT.irradiance(coef, Ntp[idx]) @ LUM, 1e-3)) ** UNSEEN_GAMMA
        # (the outside renders as with the shell's own normals (1 / f_out) unless the inside then leaves the band; never
        # darker than that by more than INNER_DARK, never lighter by more than INNER_LIMIT)
        s_lo = 1.0 / (f_out * INNER_DARK)
        s_in = np.clip(np.clip(1.0 / f_out, INNER_BAND[0] / lm, INNER_BAND[1] / lm), s_lo, INNER_LIMIT / f_out)
        ch = (out_col * E_back) / r_in[:, None]
        ch_h = med / float(med @ LUM)                       # (the photo hair's own chromaticity)
        ch2 = ch * (1.0 - INNER_HUE) + ch_h[None, :] * INNER_HUE
        ch2 /= np.maximum(ch2 @ LUM, 1e-9)[:, None]
        k_hood = 1.0 - INNER_HOOD[2] * C.smoothstep(INNER_HOOD[0], INNER_HOOD[1], Dt[idx][:, 8])
        # (and single texels far above the band, small light flecks the local mean keeps, are compressed toward it)
        l1 = r_in * s_in
        hi_t = INNER_BAND[1] * INNER_FLECK[0]
        l1 = np.where(l1 > hi_t, hi_t * (l1 / hi_t) ** INNER_FLECK[1], l1)
        l1 = np.maximum(l1, r_in * s_lo)
        new_in = (l1 * k_hood)[:, None] * ch2 / np.maximum(E_back, 1e-3)
        out_col = out_col * (1.0 - w_inner_t[:, None]) + np.minimum(new_in, amax) * w_inner_t[:, None]
        log(f'inner light: {int((w_inner_t > 0.5).sum())} texels the photo framing does not depend on render their inner '
            f'side in the band (scale p10 / 50 / 90 {np.round(np.percentile(s_in[w_inner_t > 0.5], [10, 50, 90]), 2) if (w_inner_t > 0.5).any() else []})')
    if getattr(build, '_ref_pass', False):
        # (INNER_KEEP_PHOTO's reference pass: the render of each texel's side the photo camera sees, then stop)
        R_in_t = (out_col * FT.irradiance(coef, -Nc)) @ LUM          # (the inside as three.js lights it)
        t_t = tid[idx]
        seam_ids = np.nonzero(seam)[0]
        n_F = len(Fm)
        t_f = np.where(t_t < n_F, t_t, seam_ids[np.clip(t_t - n_F, 0, max(len(seam_ids) - 1, 0))])
        s_v = np.zeros(len(V)); c_v = np.zeros(len(V))
        for k_ in range(3):
            np.add.at(s_v, Fm[t_f, k_], R_in_t)
            np.add.at(c_v, Fm[t_f, k_], 1.0)
        build.inner_ref = dict(idx=(idx[0].copy(), idx[1].copy()), R=out_col * FT.irradiance(coef, Nv), A=out_col.copy(),
                               R_in_v=np.where(c_v > 0, s_v / np.maximum(c_v, 1.0), 0.0))
        log(f'inner light: reference pass done ({time.time() - t0:.1f}s)')
        return {}
    if INNER_LIGHT and INNER_KEEP_PHOTO:
        ref = getattr(build, 'inner_ref', None)
        if (ref is None or len(ref['idx'][0]) != len(idx[0]) or not np.array_equal(ref['idx'][0], idx[0])
                or not np.array_equal(ref['idx'][1], idx[1])):
            C.degraded('hair_shell', 'INNER_KEEP_PHOTO: no reference pass with the same texels')
        else:
            # (the texels the photo framing depends on render as without INNER_LIGHT under the new normals)
            w_dep = visible.astype(float) * (1.0 - g_free) * ~on_patch
            col_dep = np.minimum(ref['R'] / np.maximum(FT.irradiance(coef, Nv), 1e-3), amax_t)
            col_dep = np.minimum(col_dep, np.maximum(out_col, ref['A'] * INNER_KEEP_MAX))
            d_r = np.abs((col_dep - out_col) @ LUM) / np.maximum(out_col @ LUM, 1e-6)
            log(f'inner light: {int((w_dep > 0.5).sum())} texels the photo framing depends on keep its render '
                f'({int(((w_dep > 0.5) & (d_r > 0.05)).sum())} of them changed by > 5 %)')
            out_col = out_col * (1.0 - w_dep[:, None]) + col_dep * w_dep[:, None]
    # alpha: the photo's matte where the camera sees the shell (face-on, or next to skin), else solid
    # with jagged strand ends along the open lower boundary
    # (where the photo camera sees the boundary the ends stay as tuned at the photo framing: 10 mm, per texel)
    END_PHOTO = 0.010
    ends = np.clip(Dc / END_PHOTO, 0.0, 1.0)
    nz_end = np.clip((strand_noise(phi_c, s_c, seed=9) - 0.30) / 0.40, 0.0, 1.0)
    # each strand group ends in a point, not a square: a fine triangle wave across the strands
    tri = np.abs(((phi_c / (2 * math.pi) * 330.0) % 1.0) * 2.0 - 1.0)
    a_unseen = np.where(Dc >= END_PHOTO, 1.0, ((0.75 * nz_end + 0.25 * tri) < ends).astype(float))
    # off-axis: pointed locks of different lengths, soft-edged (no straight hem, no blocky teeth). Where the hair
    # hangs beside the neck they stay short (from the front quarters the background showed through between them);
    # never where the photo camera sees the shell (its outline there is the photo's), nor on the hair over the ear
    # tops (its ends are the photo's hair edge)
    free = C.smoothstep(CURTAIN_Z[0], CURTAIN_Z[1], Pc[:, 2])
    # (r8: at the back of the head, well behind the head's middle plane, the locks are not short: the nape hem
    # must not be a ruler-straight row of 3 mm teeth)
    cam_dir_ = (C.CAM_CHAR - c) / np.linalg.norm(C.CAM_CHAR - c)
    w_back_hem = C.smoothstep(NAPE_HEM_PLANE[0], NAPE_HEM_PLANE[1], np.sum((Pc - c) * cam_dir_, 1))
    k_len = 1.0 - (1.0 - END_FREE) * free * (1.0 - w_back_hem)
    g_alpha = np.where(visible_loose | on_patch, 0.0, 1.0)
    a_unseen = a_unseen * (1.0 - g_alpha) + lock_ends(phi_c, s_c, rho_c, Dc / k_len) * g_alpha
    # no strand-end teeth where the camera sees the shell over the photo's hair (they showed as a
    # comb over the ear at the photo framing)
    a_unseen = np.where(visible & src['hair_core'][viy, uix], 1.0, a_unseen)
    # along the skin: opaque down to the matte's EDGE_CUT (the photo's own colour carries the ramp)
    cut_e = EDGE_CUT
    sl_w = Dt[idx][:, 6]
    if SIDE_SLIDE and (sl_w > 0).any():
        # (r9 fix pass: the slid texels take a smoother matte, cut nearer its middle; see SIDE_SLIDE_CUT / _MATTE_BLUR)
        a_soft = C.sample_bilinear(C.gaussian_blur(src['alpha'], SIDE_SLIDE_MATTE_BLUR)[..., None], uvp)[:, 0]
        a_ph = a_ph + C.smoothstep(0.0, 0.3, sl_w) * (a_soft - a_ph)
        cut_e = EDGE_CUT + (SIDE_SLIDE_CUT - EDGE_CUT) * C.smoothstep(0.02, 0.2, sl_w)
    a_ph = np.where(is_edge0, np.clip(0.5 + (a_ph - cut_e) / (2.0 * EDGE_SOFT), 0.0, 1.0), a_ph)
    w_alpha = np.where(is_edge0, 1.0, w_alpha)
    alpha = a_ph * w_alpha + a_unseen * (1 - w_alpha)
    # the hem around the ears (EAR_HEM): the photo's matte where the photo camera sees the shell face-on enough, with
    # the hem's lock tips instead of the per-texel strand ends (and the hem's lower boundary, hem_seeds); else the hem
    # alone, clipped on seen texels to the photo's hair (smooth signed distance)
    if (w_ez > 0).any():
        s_px = C.sample_bilinear(src['sdf'][..., None], uvp)[:, 0]
        # (only next to Kyle's skin and ears, as the matte: along the outline against the background grazing texels
        # stay opaque, else the side shows holes wherever the outline is a few px off)
        mz = C.sample_bilinear(C.gaussian_blur(src['matte_zone'].astype(float), 2.0)[..., None], uvp)[:, 0]
        clip_ = 1.0 - vis_b * np.clip(mz, 0.0, 1.0) * (1.0 - C.smoothstep(-EAR_HEM_SDF, EAR_HEM_SDF, s_px))
        a_lock = hem_locks(phi_c, rho_c, Dt[idx][:, 4])
        a_lock_ph = np.where(visible & src['hair_core'][viy, uix], 1.0, a_lock)
        a_ez = p_ph * (a_ph * w_alpha + a_lock_ph * (1.0 - w_alpha)) + (1.0 - p_ph) * a_lock * clip_
        alpha = alpha + w_ez * (a_ez - alpha)
        if SEEN_TIPS:
            # (the seen part: next to Kyle's skin and ears only, on the main shell, near the hem's lower boundary)
            Dh_ = Dt[idx][:, 4]
            w_t = w_ez * p_ph * np.clip(mz, 0.0, 1.0) * ~on_patch * (Dh_ < SEEN_TIP_LEN)
            a_t = seen_tips(phi_c, rho_c, Dh_)
            alpha = alpha * (1.0 - w_t * (1.0 - a_t))
            log(f'seen tips: {int((w_t > 0.5).sum())} texels of the seen hem take lock tips '
                f'({int(((w_t > 0.5) & (a_t < 0.5)).sum())} cut)')
    if SHEET_LOCKS and on_sheet.any():
        # (r8: the sheet behind Kyle's right ear hung below the shell's hem as a dark rectangle from the side: where the
        # photo camera does not see it its lower end takes the nape's lock tips)
        sel_sh = on_sheet & ~visible_loose
        a_sh = lock_ends(phi_c, s_c, rho_c, Dc)
        alpha = np.where(sel_sh, alpha * a_sh, alpha)
        log(f'ear back curtain: lock tips on {int(sel_sh.sum())} texels the photo camera does not see')
    if EAR_BACK and y_back_sheet is not None:
        w_ledge = (C.smoothstep(EAR_LEDGE_X[0], EAR_LEDGE_X[1], uvp[:, 0])
                   * (1.0 - C.smoothstep(EAR_LEDGE_X[2], EAR_LEDGE_X[3], uvp[:, 0]))
                   * C.smoothstep(EAR_LEDGE_ROWS[0], EAR_LEDGE_ROWS[1], uvp[:, 1])
                   * (1.0 - C.smoothstep(EAR_LEDGE_ROWS[2], EAR_LEDGE_ROWS[3], uvp[:, 1])))
        # (in front of the sheet's plane only: behind it the same rows hold the back hair, whose outside these texels
        # are from behind; the z-buffer cannot decide: the front layer's geometry reaches below its alpha's cut)
        # (back faces by the triangles' own winding, as three.js draws them: the interpolated normals lie almost
        # edge-on to the photo camera on the ledge)
        fP_ = tri_P[tid[idx]]
        face_fac = np.sum(np.cross(fP_[:, 1] - fP_[:, 0], fP_[:, 2] - fP_[:, 0]) * view, 1)
        ledge = (~on_patch & inside & (face_fac < 0) & (Pc[:, 0] < c[0] - 0.05)
                 & (Pc[:, 1] < y_back_sheet - 0.001) & (w_ledge > 0.5))
        alpha = np.where(ledge, 0.0, alpha)
        log(f'ear back curtain: {int(ledge.sum())} ledge texels under the cut cleared')
        log(f'ear hem: {int((w_ez > 0).sum())} texels in the zone, {int(((w_ez > 0.5) & (p_ph < 0.5)).sum())} take the '
            f'synthesized hem ({int(((w_ez > 0.5) & (p_ph < 0.5) & (vis_b > 0.5)).sum())} of them seen by the photo camera); '
            f'{n_st} seen through the transparent front layer')
    # the ear patch's texels the face hides from the photo camera: no hair (EAR_PATCH_FACE_HIDDEN)
    if EAR_PATCH_FACE_HIDDEN and on_ear_patch.any():
        hid_face = on_ear_patch & inside & (depp > zb_face[viy, uix] + 0.0015)
        alpha = np.where(hid_face, 0.0, alpha)
        log(f'ear patch: {int(hid_face.sum())} texels hidden by the face cleared')
    if N1_CLEAR and clear_f.any():
        w_clr_t = Dt[idx][:, 9]
        clr_t = ~on_patch & (w_clr_t > N1_CLEAR_EDGE[0] + N1_CLEAR_EDGE[1] * strand_noise(phi_c, s_c, seed=211))
        # (where the photo ray meets the ear behind the lock and the ear-top patch does not carry the photo there, the
        # lock stays: KM_Head's ear reaches ~3 px past the photo's ear rim, the lock covered it at the photo framing)
        pa_img = np.zeros((C.IMG_H, C.IMG_W))          # (where the ear-top patch draws hair at the photo framing)
        sel_p = on_ear_patch & visible & inside
        np.maximum.at(pa_img, (viy[sel_p], uix[sel_p]), alpha[sel_p])
        on_ear_ = (zb_occ[viy, uix] < depp + N1_CLEAR_EAR) & (pa_img[viy, uix] < 0.5)
        n_keep = int((clr_t & on_ear_).sum())
        clr_t &= ~on_ear_
        alpha = np.where(clr_t, 0.0, alpha)
        log(f'N1 clear: {int(clr_t.sum())} texels cleared ({n_keep} over the ear rim kept)')
    if getattr(build, 'keep_texdbg', False):          # dev tools only (off in builds): the alpha's inputs per texel
        build.texdbg = dict(idx=idx, cov_t=cov_t, visible=visible, visible_loose=visible_loose, fa=fa, fac=fac,
                            w_alpha=w_alpha, a_ph=a_ph, a_unseen=a_unseen, Dc=Dc, Dany=Dany, on_patch=on_patch,
                            in_matte=in_matte, is_edge=is_edge, g_free=g_free, alpha=alpha, Pc=Pc, uvp=uvp,
                            w_ez=w_ez, p_ph=p_ph, visible0=visible0, see_thr=see_thr, patch_k=Dt[idx][:, 2],
                            out_col=out_col, Nc=Nc, depp=depp, zb_face_t=zb_face[viy, uix], zb_occ_t=zb_occ[viy, uix],
                            Dhem=Dt[idx][:, 4], Dany_=Dany, slid=Dt[idx][:, 6], w_inner=w_inner_t, w_inner_z=Dt[idx][:, 7])
    if SIDE_SLIDE and SIDE_SLIDE_L_CLEAR and 'L' in SIDE_SLIDE_SIDES and n_patchV:
        pv_f = patch_v[Fm[n_mainF:]]
        ep_f = (pv_f.min(1) >= 1.0) & (pv_f.max(1) < 1.5) & (V[Fm[n_mainF:]].mean(1)[:, 0] > c[0])
        if ep_f.any():
            Fe_ = Fm[n_mainF:][ep_f]
            zb_eL = FT.zbuffer(ps[Fe_], ds[Fe_], C.IMG_W, C.IMG_H)
            clr = (Dt[idx][:, 6] > 0.05) & (Pc[:, 0] > c[0]) & ~on_patch & np.isfinite(zb_eL[viy, uix])
            alpha = np.where(clr, 0.0, alpha)
            log(f'side slide: {int(clr.sum())} slid texels on Kyle\'s left over the ear-top patch cleared')
    img = np.ones((TEX, TEX, 4))
    img[..., :3] = C.linear_to_srgb(np.clip(base, 0, 1))
    img[idx[0], idx[1], :3] = C.linear_to_srgb(np.clip(out_col, 0, 1))
    al = np.ones((TEX, TEX))
    al[idx] = np.clip(alpha, 0, 1)
    # close pinholes: transparent specks surrounded by opaque hair, away from any edge and from skin
    opaque = (al >= 0.5).astype(float)
    frac = C.gaussian_blur(opaque, 2.0)
    pin = np.zeros((TEX, TEX), bool)
    pin[idx] = (Dany > 0.006) & ~near_skin
    al = np.where(pin & (al < 0.5) & (frac > 0.6), 1.0, al)
    # small opaque islands in the ear hem's zone go (EAR_ISLANDS): floating specks and dashes up close
    if EAR_HEM and EAR_ISLANDS and (w_ez > 0).any():
        al, n_isl = ear_islands(al, cov_t, idx, w_ez, visible, uvp)
        log(f'ear hem: {n_isl} small opaque islands cleared')
    # the ear patch's texels the photo camera does not see through the main shell's alpha (EAR_PATCH_UNSEEN_GAIN)
    on_ep = on_ear_patch & inside & ~on_sheet       # (not the sheet behind the right ear: its top is matched, EAR_BACK_BAND)
    if EAR_PATCH_UNSEEN_GAIN != 1.0 and on_ep.any():
        seen_ep = patch_seen(uvp[on_ep], depp[on_ep], ps, ds, Fm[:n_mainF], loops_uv[:n_mainF], al, zb_occ)
        # (hair only: the texels carrying the photo itself, its skin included, keep their colour; never above the
        # brightest plausible hair albedo)
        k_ep = np.nonzero(on_ep)[0][~seen_ep]
        k_ep = k_ep[~is_photo[k_ep]]
        lin = C.srgb_to_linear(img[idx[0][k_ep], idx[1][k_ep], :3])
        img[idx[0][k_ep], idx[1][k_ep], :3] = C.linear_to_srgb(np.minimum(lin * EAR_PATCH_UNSEEN_GAIN, amax))
        log(f'ear patch: {len(k_ep)} of {int(on_ep.sum())} texels not seen at the photo framing lightened')
    img[..., 3] = al
    cover_f = np.zeros(0, int)
    if COVER_HOLES:
        hole_tx = np.zeros((TEX, TEX), bool)
        hole_tx[idx] = visible & (fac < -0.2) & in_matte & ~on_patch & (al[idx] < 0.5)
        hole_tx = C.gaussian_blur(hole_tx.astype(float), 2.5) > 0.12
        P3 = V[Fm[:n_mainF]]
        U3 = loops_uv[:n_mainF]
        bw = np.array([(1/3, 1/3, 1/3), (0.6, 0.2, 0.2), (0.2, 0.6, 0.2), (0.2, 0.2, 0.6), (0.45, 0.45, 0.1), (0.1, 0.45, 0.45), (0.45, 0.1, 0.45)])
        hits = np.zeros(n_mainF)
        for w3 in bw:
            uvq = (U3 * w3[None, :, None]).sum(1)
            xx = np.clip(((uvq[:, 0] % 1.0) * TEX).astype(int), 0, TEX - 1)
            yy = np.clip(((1.0 - uvq[:, 1]) * TEX).astype(int), 0, TEX - 1)
            hits += hole_tx[yy, xx]
        cover_f = np.nonzero(hits / len(bw) >= COVER_MIN_SHARE)[0]
        # (and the ring of faces around them: the skin showed past the sampled texels' edge)
        sel_ = np.zeros(n_mainF, bool); sel_[cover_f] = True
        vsel_ = np.zeros(len(V), bool); vsel_[Fm[cover_f].ravel()] = True
        for _ in range(4):
            sel_ |= vsel_[Fm[:n_mainF]].any(1) & (hits > 0)
            vsel_[Fm[:n_mainF][sel_].ravel()] = True
        cover_f = np.nonzero(sel_)[0]
        log(f'hole cover: {len(cover_f)} shell faces over photo-matte holes seen from inside get a single-sided cover')
    img[..., 3] = al
    # pad the islands' colour and alpha outward (filtering and mip levels at an island's edge then
    # see the edge's own values: no dotted line where the shell is cut), alpha 1 further out
    img = _pad(img, cov_t, 10)
    C.save_png(C.tex_path(OUT_NAME), img)               # straight (unassociated) alpha
    log(f'wrote textures/{OUT_NAME} ({time.time() - t0:.1f}s)')

    # --- object, material, skinning
    loops = loops_uv.reshape(-1, 2)
    me = C.mesh_from_arrays(OBJ_SHELL, V, [tuple(int(i) for i in f) for f in Fm], uvs=loops)
    # behind and below Kyle's right ear the exported normals are the smoothed ones the bake lit (RIGHT_NAPE); elsewhere
    # Blender's own vertex normals, as before
    w_ex = np.concatenate([np.where(side_moved > 0, 1.0, w_nape_v), np.zeros(len(V) - len(w_nape_v))])   # (the bake's own normals there)
    w_ex = np.maximum(w_ex, np.clip(4.0 * w_inner_v, 0.0, 1.0))         # (INNER_LIGHT's zone too)
    if (w_ex > 0).any():
        n_bl = np.zeros(len(V) * 3, np.float32)
        me.vertex_normals.foreach_get('vector', n_bl)
        n_bl = n_bl.reshape(-1, 3).astype(float)
        w_ = np.clip(w_ex, 0.0, 1.0)[:, None] if len(vn) == len(V) else np.zeros((len(V), 1))
        n_ex = n_bl * (1.0 - w_) + (vn if len(vn) == len(V) else n_bl) * w_
        n_ex /= np.maximum(np.linalg.norm(n_ex, axis=1, keepdims=True), 1e-12)
        me.normals_split_custom_set_from_vertices([tuple(v_) for v_ in n_ex])
    mat = C.pbr_material(MAT_SHELL, base_color_tex=C.tex_path(OUT_NAME), alpha_clip=True, double_sided=True,
                         roughness=ROUGHNESS, specular_level=SPECULAR)
    mat['km_subject_converted'] = True
    me.materials.append(mat)
    col_ = collection or bpy.context.scene.collection
    ob = C.object_from_mesh(OBJ_SHELL, me, col_)
    # weights: one smooth neck-share field over the main shell (KM_Head's share under it, smoothed over the
    # mesh); the patches, the cards and the cap take it from their closest shell point (shell_neck_share,
    # adopt_shell_share), so nothing slides against the shell when the head turns
    n_main_v = len(V) - n_patchV
    wn = np.zeros(len(V))
    wn[:n_main_v] = shell_neck_share(V[:n_main_v], Fm[:n_mainF], head, bvh_hood)
    from mathutils.bvhtree import BVHTree
    main_bvh = BVHTree.FromPolygons([tuple(p) for p in V[:n_main_v]], [tuple(int(i) for i in f) for f in Fm[:n_mainF]])
    if n_patchV:
        wn[n_main_v:] = wn_patch
        # the cap's faces moved into the shell (in the gap between a curtain and the jaw) move with the shell
        # around them; the hair over the ear tops keeps the ear's share (it moves with the ear)
        cap_v = n_main_v + np.nonzero(np.asarray(opq_patch, bool))[0]
        if len(cap_v):
            wn[cap_v] = closest_share(V[cap_v], main_bvh, V[:n_main_v], Fm[:n_mainF], wn[:n_main_v], wn[cap_v])
    _write_neck_share(ob, wn)
    card_stats = {}
    if DROP_FRONT_CARDS:
        from mathutils import Vector
        from mathutils.bvhtree import BVHTree
        # (the main shell only: the patches lie under it, deeper than the cards)
        shell_bvh = BVHTree.FromPolygons([tuple(p) for p in V], [tuple(int(i) for i in f) for f in Fm[:n_mainF]])
        src['zb_all'] = zb
        try:
            k_ = HR.ctx()
            whorl = HR.posed(k_, k_.whorl)[0]
            # onto the shell, along the ray from the star centre
            hw = shell_bvh.ray_cast(Vector(c), Vector((whorl - c) / np.linalg.norm(whorl - c)), 0.4)
            whorl = np.array(hw[0]) if hw[0] is not None else whorl
        except Exception as e:  # pragma: no cover
            C.degraded('hair_shell', 'crown whorl unavailable (hair.ctx / posed / whorl): cards near the crown stay', e)
            whorl = None
        # (each ear point's ear top: the cards near the ears and below their tops lie closer on the shell too)
        z_top_pts = np.zeros(len(ear_pts))
        o_ = 0
        for a_, b_, *rest in (rng_ or []):
            n_ = int(b_) - int(a_)
            z_top_pts[o_:o_ + n_] = np.percentile(Xh[int(a_):int(b_), 2], 98) if n_ else 0.0
            o_ += n_
        card_stats = fit_cards_to_shell(cards, c, shell_bvh, src, crown=whorl,
                                        ear_kd=(kd_e, z_top_pts) if (EAR_HEM and kd_e is not None) else None)
    # the cap's faces through the shell go too (cap_faces_crossing: shards beside the shell's edge at the head-turn
    # extremes; the shell lies behind them)
    cap_cross = np.zeros(0, int)
    if CAP_CROSS_DROP and cap is not None and cap.type == 'MESH' and len(cap.data.polygons):
        cap_cross = np.setdiff1d(cap_faces_crossing(cap, V, Fm), np.union1d(cap_moved, cap_dropped))
        if len(cap_cross):
            log(f'KM_HairCap: {len(cap_cross)} faces through the shell dropped')
    if len(cap_moved) or len(cap_cross) or len(cap_dropped):
        # the cap's faces that moved into the shell (and those through it, and those dropped behind Kyle's right ear)
        # go from KM_HairCap
        import bmesh
        bm = bmesh.new()
        bm.from_mesh(cap.data)
        bm.faces.ensure_lookup_table()
        gone_ = np.union1d(np.union1d(cap_moved, cap_cross), cap_dropped)
        bmesh.ops.delete(bm, geom=[bm.faces[int(i)] for i in gone_], context='FACES')
        bm.to_mesh(cap.data)
        bm.free()
        cap.data.update()
        card_stats['cap_faces_moved'] = int(len(cap_moved))
        card_stats['cap_faces_crossing_dropped'] = int(len(cap_cross))
        card_stats['cap_faces_dropped_right_nape'] = int(len(cap_dropped))
    if COVER_HOLES and len(cover_f) and cap is not None and cap.type == 'MESH':
        import bmesh
        Fc_ = Fm[cover_f]
        used_ = np.unique(Fc_)
        remap_ = np.full(len(V), -1)
        remap_[used_] = np.arange(len(used_))
        Vc_ = V[used_] + vn[used_] * COVER_OFFSET
        Mi_ = np.linalg.inv(np.asarray(cap.matrix_world, float))
        Vl_ = Vc_ @ Mi_[:3, :3].T + Mi_[:3, 3]
        bm = bmesh.new()
        bm.from_mesh(cap.data)
        bvs = [bm.verts.new(tuple(p_)) for p_ in Vl_]
        for f_ in remap_[Fc_]:
            try:
                bm.faces.new((bvs[f_[0]], bvs[f_[1]], bvs[f_[2]]))
            except ValueError:
                pass
        bm.normal_update()
        bm.to_mesh(cap.data)
        bm.free()
        cap.data.update()
        card_stats['cover_faces'] = int(len(cover_f))
    # the cards and the cap take the shell's neck share at their closest shell point
    for o in (cards, cap):
        if o is not None and o.type == 'MESH' and len(o.data.vertices):
            card_stats[f'share_{o.name}'] = adopt_shell_share(o, main_bvh, V[:n_main_v], Fm[:n_mainF], wn[:n_main_v])
    build.stats = dict(verts=len(V), tris=len(Fm), photo_texels=int(good.sum()), albedo_median=[float(x) for x in med],
                       neck_weighted=int((wn > 0.005).sum()), **card_stats,
                       seconds=round(time.time() - t0, 1))
    log(f'done: {build.stats}')
    return {OBJ_SHELL: ob}
