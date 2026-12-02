"""Segment the reference photo into person / hair / skin / hoodie / tee masks.

Run with Blender's bundled python (numpy + OpenImageIO):
    $BLENDER_PY tools/make_masks.py
Writes reference/masks/{person,hair,skin,hoodie,tee,face}.png (8-bit, 1 = inside) and
reference/masks/check.png (colour-coded over the photo).

The silhouettes start from the hand-traced polygons in reference/landmarks.json and are
refined by colour only where the colour evidence is unambiguous: hair/hoodie are much
darker than the sky, hills, road and straw; skin is the only saturated orange-pink
inside the head. Where the hair meets dark trees (beside the ears) the traced outline wins.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import common as C  # noqa: E402

L = C.landmarks()
img = C.photo()
H, W, _ = img.shape
mx, mn = img.max(-1), img.min(-1)
V = mx
S = np.where(mx > 1e-4, (mx - mn) / np.maximum(mx, 1e-4), 0)
r, g, b = img[..., 0], img[..., 1], img[..., 2]
dd = np.maximum(mx - mn, 1e-6)
hue = np.where(mx == r, ((g - b) / dd) % 6, np.where(mx == g, (b - r) / dd + 2, (r - g) / dd + 4)) * 60


def poly_mask(poly):
    py = np.array([p[1] for p in poly], float)
    px = np.array([p[0] for p in poly], float)
    Y, X = np.mgrid[0:H, 0:W]
    X = X + 0.5
    Y = Y + 0.5
    inside = np.zeros((H, W), bool)
    j = len(poly) - 1
    for i in range(len(poly)):
        cond = ((py[i] > Y) != (py[j] > Y)) & (X < (px[j] - px[i]) * (Y - py[i]) / (py[j] - py[i] + 1e-12) + px[i])
        inside ^= cond
        j = i
    return inside


def shift(m, dy, dx):
    out = np.zeros_like(m)
    ys = slice(max(dy, 0), H + min(dy, 0)); yd = slice(max(-dy, 0), H + min(-dy, 0))
    xs = slice(max(dx, 0), W + min(dx, 0)); xd = slice(max(-dx, 0), W + min(-dx, 0))
    out[ys, xs] = m[yd, xd]
    return out


def dilate(m, n=1):
    for _ in range(n):
        m = m | shift(m, 1, 0) | shift(m, -1, 0) | shift(m, 0, 1) | shift(m, 0, -1)
    return m


def erode(m, n=1):
    return ~dilate(~m, n)


# ------------------------------------------------------------------ person silhouette
hair_poly = [tuple(p) for p in L['hair_outline']['points']]
hood = L['hoodie']
person_poly = hair_poly + [tuple(p) for p in hood['outline_L'][1:]] + [(W, H), (0, H)] + [tuple(p) for p in hood['outline_R'][::-1][:-1]]
person0 = poly_mask(person_poly)
band = dilate(person0, 10) & ~erode(person0, 10)
dark = (V < 0.27)
bright_bg = (V > 0.34) | ((hue > 280) & (V > 0.3))          # sky, hills, road, straw, walls
# in the band: dark pixels join, bright background leaves; elsewhere keep the traced shape
person = person0.copy()
person[band & dark] = True
person[band & bright_bg & ~(hue < 30) ] = False
# skin-coloured straw at the lower corners must not join: only allow additions above the hood line
person[(np.mgrid[0:H, 0:W][0] > 900) & ~person0] = False
person = erode(dilate(person, 2), 2)

# ------------------------------------------------------------------ skin
head_poly = hair_poly + [(728, 893), (712, 930), (708, 975), (707, 995)] + [tuple(p) for p in L['neck']['tee_neckline'][::-1]] + [(452, 930), (392, 893)]
head = poly_mask(head_poly) & person
skin_col = ((hue < 32) | (hue > 340)) & (S > 0.22) & (V > 0.30) & (r > b)
skin = head & skin_col
# eyes, lips and nostrils sit inside the face: keep them as skin-region (the texture bake
# treats them separately), so close small holes inside the face outline
face_poly = [tuple(p) for p in L['face_outline']['R']] + [tuple(p) for p in L['face_outline']['L'][::-1]]
face_poly = [(447, 720), (452, 700), (462, 680), (475, 660)] + [tuple(p) for p in L['bangs_edge']['points'][4:-1]] + [(712, 720)] + face_poly[len(L['face_outline']['R']):][::-1]
face_region = poly_mask([tuple(p) for p in L['bangs_edge']['points']] + [tuple(p) for p in L['face_outline']['L']] + [tuple(p) for p in L['face_outline']['R'][::-1]])
for e in ('eye_R', 'eye_L'):
    fiss = poly_mask([tuple(p) for p in L[e]['upper']] + [tuple(p) for p in L[e]['lower'][::-1]])
    skin |= dilate(fiss, 1) & face_region
nost = np.zeros((H, W), bool)
for k in ('nostril_R', 'nostril_L'):
    cx, cy = L['nose'][k]
    Y, X = np.mgrid[0:H, 0:W]
    nost |= ((X - cx) / 10.0) ** 2 + ((Y - cy) / 7.0) ** 2 < 1
skin |= nost & face_region
mouth = poly_mask([tuple(p) for p in L['mouth']['upper_vermilion']] + [tuple(p) for p in L['mouth']['lower_vermilion'][::-1]])
skin |= dilate(mouth, 2)
# remove isolated skin specks inside the hair (lit strands) : keep skin connected to the face
seed = np.zeros((H, W), bool); seed[760, 580] = True; seed[980, 580] = True
cur = seed & skin
while True:
    nxt = dilate(cur, 6) & skin
    if (nxt == cur).all():
        break
    cur = nxt
skin = cur
hair = head & ~skin & (V < 0.45) & (np.mgrid[0:H, 0:W][0] < 905)
hair = erode(dilate(hair, 1), 1)

# ------------------------------------------------------------------ tee + hoodie
tee_poly = [tuple(p) for p in L['neck']['tee_neckline']] + [tuple(p) for p in hood['hood_inner_L'][::-1][1:3]][::-1] + [tuple(p) for p in hood['hood_inner_L'][::-1]] + []
tee_region = poly_mask([tuple(p) for p in L['neck']['tee_neckline']] + [(710, 1000), (690, 1030), (660, 1060), (625, 1082), (561, 1094), (520, 1078), (485, 1045), (458, 1010)])
tee = tee_region & person & ~skin & (V < 0.2)
hoodie = person & ~skin & ~hair & ~tee & (np.mgrid[0:H, 0:W][0] > 880)

out = C.MASK_DIR
for name, m in [('person', person), ('hair', hair), ('skin', skin), ('hoodie', hoodie), ('tee', tee), ('face', face_region)]:
    C.save_png(out / f'{name}.png', m.astype(np.float32))
    print(f'{name:7s} {int(m.sum()):7d} px')

vis = img * 0.45
vis[hair] = vis[hair] * 0.5 + np.array([0.9, 0.1, 0.9]) * 0.5
vis[skin] = vis[skin] * 0.5 + np.array([1.0, 0.6, 0.1]) * 0.5
vis[hoodie] = vis[hoodie] * 0.5 + np.array([0.1, 0.5, 1.0]) * 0.5
vis[tee] = vis[tee] * 0.5 + np.array([0.1, 1.0, 0.3]) * 0.5
edge = person & ~erode(person, 1)
vis[edge] = (1, 1, 1)
C.save_png(out / 'check.png', vis)
