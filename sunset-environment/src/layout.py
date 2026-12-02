"""Terrain meshes, road, far-hill macro texture and asset placement.

The terrain is a camera-centred polar grid, so triangle density follows screen
density: fine at the viewer's feet, coarse on the far hills. It is split into
three named objects by distance. Large-scale colour comes from one painted
"macro" albedo function (``macro_albedo``): far hills get it as a texture, the
nearer tiling materials get it as a vertex tint, so both read as one landscape.
"""
from __future__ import annotations

import math

import bpy
import numpy as np

import common as C
import terrain as T

# Far-hill macro texture extent (metres) and resolution.
MACRO_X = (-3200.0, 3200.0)
MACRO_Y = (250.0, 4650.0)
MACRO_RES = (4096, 2048)          # (width, height)
NEAR_R, MID_R = 75.0, 450.0      # object split radii

# Linear albedos of the hill cover types (dry California annual grassland). At dusk the
# viewer-facing hill faces are lit only by the dim sky opposite the afterglow: the photo's
# far grass reads dark brown under a lavender haze, with near-black scrub in every gully.
# Calibrated against clean photo boxes (tools/compare.py) after the lighting was settled.
GRASS_GOLD = np.array([0.100, 0.061, 0.030])
GRASS_DULL = np.array([0.071, 0.048, 0.029])
GRASS_PALE = np.array([0.112, 0.077, 0.046])
SCRUB = np.array([0.029, 0.026, 0.016])     # coyote brush / chamise / poison oak in the gullies
OAK = np.array([0.022, 0.027, 0.014])       # oak-bay woodland in the big ravines
BARE = np.array([0.30, 0.225, 0.155])


# ============================================================== macro painter
FLOW_X = (-3400.0, 3400.0)
FLOW_Y = (-200.0, 4800.0)
FLOW_CELL = 8.0
_grids: dict = {}


def _box_blur(a, r):
    """Separable box blur of radius r cells (edge-clamped); 3 passes ~ Gaussian."""
    if r < 1:
        return a
    for axis in (0, 1):
        pad = [(0, 0), (0, 0)]; pad[axis] = (r + 1, r)
        c = np.cumsum(np.pad(a, pad, mode='edge'), axis=axis)
        hi = np.take(c, np.arange(2 * r + 1, c.shape[axis]), axis=axis)
        lo = np.take(c, np.arange(0, c.shape[axis] - 2 * r - 1), axis=axis)
        a = (hi - lo) / (2 * r + 1)
    return a


def _blur(a, r):
    for _ in range(3):
        a = _box_blur(a, r)
    return a


def landscape_grids():
    """Height, drainage and woodland grids over the whole landscape (cached).

    Drainage uses D8 steepest-descent flow accumulation, so woodland follows
    the branching ravines the way oak/bay forest does on East Bay hills.
    """
    if 'H' in _grids:      # (other caches, e.g. house_density, may already sit in _grids)
        return _grids
    cell = FLOW_CELL
    nx = int((FLOW_X[1] - FLOW_X[0]) / cell); ny = int((FLOW_Y[1] - FLOW_Y[0]) / cell)
    xs = FLOW_X[0] + (np.arange(nx) + 0.5) * cell
    ys = FLOW_Y[0] + (np.arange(ny) + 0.5) * cell
    X, Y = np.meshgrid(xs, ys)
    H = T.height(X, Y)
    # D8 receivers
    best = np.zeros(H.shape); rec = np.full(H.shape, -1, np.int64)
    idx = np.arange(H.size).reshape(H.shape)
    Hp = np.pad(H, 1, mode='edge'); Ip = np.pad(idx, 1, mode='constant', constant_values=-1)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            nb = Hp[1 + dy:1 + dy + ny, 1 + dx:1 + dx + nx]
            ni = Ip[1 + dy:1 + dy + ny, 1 + dx:1 + dx + nx]
            drop = (H - nb) / (cell * math.hypot(dx, dy))
            better = (drop > best) & (ni >= 0)
            best = np.where(better, drop, best); rec = np.where(better, ni, rec)
    order = np.argsort(H.ravel())[::-1].tolist()
    recl = rec.ravel().tolist()
    acc = [1.0] * H.size
    for i in order:
        r = recl[i]
        if r >= 0:
            acc[r] += acc[i]
    area = np.array(acc).reshape(H.shape) * cell * cell          # m^2 draining through cell
    loga = np.log10(area)
    channel = np.clip((loga - 3.55) / 1.2, 0, 1)                 # >0.35 ha catchment
    lap = (np.roll(H, 1, 0) + np.roll(H, -1, 0) + np.roll(H, 1, 1) + np.roll(H, -1, 1) - 4 * H) / cell ** 2
    hollow = np.clip(_blur(lap, 3) * 420.0, 0, 1)
    convex = np.clip(-_blur(lap, 3) * 420.0, 0, 1)
    gx = np.gradient(H, cell, axis=1); gy = np.gradient(H, cell, axis=0)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    on_hill = T.smoothstep(28, 70, H) * T.smoothstep(0.995, 0.93, H / (T.ridge_height(X) + 1e-3))
    # woodland follows the terrain's own ravine folds on the hill faces (the same noise
    # that carves them), plus the flow-accumulation channels that join them
    face = T.hill_face(X, Y)
    rav = T.gully(X / T.S, Y / T.S)
    spur = T.ridged(X / T.S / 300.0, Y / T.S / 520.0, 4, seed=3)
    fold = np.clip(T.smoothstep(-0.12, -0.38, rav) + 0.5 * T.smoothstep(0.28, 0.2, spur) * T.smoothstep(0.0, -0.2, rav), 0, 1)
    below_crest = T.smoothstep(0.998, 0.94, Y / T.ridge_distance_y(X))
    # rills: every drainage line from ~0.05 ha down carries a strip of scrub (the dark
    # dendritic streaks of the photo's hills); it widens as the catchment grows
    rill_ok = on_hill * below_crest   # where drainage lines carry scrub (painted as strokes)
    # woodland (oak/bay) only in the big ravines low on the hills and in the belt above
    # the houses; the broad ravine folds are scrub, not forest
    wood = np.clip(_blur(channel, 2) * 1.8 + 0.25 * hollow, 0, 1) * on_hill
    wood = wood * T.smoothstep(0.80, 0.55, H / (T.ridge_height(X) + 1e-3))
    patchy = T.smoothstep(-0.15, 0.35, T.fbm(X / 90.0, Y / 260.0, 3, seed=88))   # folds: broken scrub, not solid
    scrub = 0.8 * fold * patchy * T.smoothstep(250, 700, Y / T.S) * below_crest * on_hill
    rill_soft = _blur(np.clip((loga - 2.85) / 0.8, 0, 1), 1) * rill_ok
    # v4: the hillside suburb (houses climb the foothills) carries no gully scrub strokes
    import placement as _P
    sub = suburb_mask(X, Y, H)
    rill_ok = rill_ok * (1 - sub)
    scrub = scrub * (1 - sub)
    near_wood = np.clip(_blur(np.maximum(wood, 0.6 * np.maximum(scrub, rill_soft)), 9) * 2.5, 0, 1)
    relief = relief_grid(H, gx, gy, cell, hollow, convex)
    _grids.update(dict(X=X, Y=Y, H=H, loga=loga, wood=wood, near_wood=near_wood, slope=slope,
                       hollow=hollow, convex=convex, scrub=scrub, rill_ok=rill_ok, rec=rec, xs=xs, ys=ys,
                       sub=sub, relief=relief))
    return _grids


def suburb_mask(x, y, h):
    """1 inside the subdivision (valley and v4 hillside streets), 0 on the open land. On the
    foothills (y > ~1.1 km) it also needs houses nearby: slopes too steep to build on stay grass."""
    import placement as _P
    lim = _P.hood_limit_height(x)
    edge = _P.hood_edge_y(x)
    m = (T.smoothstep(lim + 14, lim - 2, h) * T.smoothstep(120, 220, y) * T.smoothstep(edge + 70, edge - 10, y))
    valley = T.smoothstep(1250, 1050, y)
    return m * (valley + (1 - valley) * _sample(_house_density(), x, y))


def _sample(G, x, y):
    fx = (np.asarray(x) - FLOW_X[0]) / FLOW_CELL - 0.5
    fy = (np.asarray(y) - FLOW_Y[0]) / FLOW_CELL - 0.5
    ny, nx = G.shape
    x0 = np.clip(np.floor(fx).astype(int), 0, nx - 2); y0 = np.clip(np.floor(fy).astype(int), 0, ny - 2)
    tx = np.clip(fx - x0, 0, 1); ty = np.clip(fy - y0, 0, 1)
    return ((G[y0, x0] * (1 - tx) + G[y0, x0 + 1] * tx) * (1 - ty)
            + (G[y0 + 1, x0] * (1 - tx) + G[y0 + 1, x0 + 1] * tx) * ty)


def _house_density():
    """0..1 grid (flow grid): 1 within ~30 m of a placed house (placement is deterministic)."""
    if 'house_density' in _grids:
        return _grids['house_density']
    import placement as _P
    nx = int((FLOW_X[1] - FLOW_X[0]) / FLOW_CELL); ny = int((FLOW_Y[1] - FLOW_Y[0]) / FLOW_CELL)
    cnt = np.zeros((ny, nx))
    for hp in _P.houses(_P.streets(), styles=list(_P.STYLE_WEIGHTS)):
        i = int((hp.y - FLOW_Y[0]) / FLOW_CELL); j = int((hp.x - FLOW_X[0]) / FLOW_CELL)
        if 0 <= i < ny and 0 <= j < nx:
            cnt[i, j] += 1
    d = _blur(cnt, 3)                      # ~25 m box^3 kernel
    _grids['house_density'] = T.smoothstep(0.004, 0.03, d)
    return _grids['house_density']


# Relief (v4). At dusk the far faces are lit only by the sky; Cycles' soft sky light on the coarse
# far mesh left them nearly flat (photo luminance 5-95 % spread 38 levels, render 17). The photo's
# relief: crests and upper slopes that see the bright western sky over the ridge are pale straw,
# hollows, ravines and the steep viewer-facing lower faces are dark brown. Baked into the albedo
# (also lights the browser, whose IBL has no occlusion):
#   relief = svf^RELIEF_SVF * (1 + RELIEF_DIR * (n.L - mean)) * (1 + 0.30 convex - 0.35 hollow)
# normalised to mean 1 on the visible faces, then contrast-scaled by RELIEF_GAMMA.
RELIEF_SVF = 1.6
RELIEF_DIR = 1.3
RELIEF_L = (-0.45, 0.55, 1.0)    # the photo's spurs are lit from the upper left (afterglow, WNW) and above
RELIEF_GAMMA = 1.8
RELIEF_WARM = (0.22, 0.0, -0.40)  # per-channel extra exponent: lit = warmer straw, shade = cooler
HILL_TINT = (1.34, 1.40, 1.80)    # linear gain on the open-hill grass (calibrated; v4 height haze)
HILL_TINT_Z = (15.0, 70.0)        # metres: off on the valley floor, full on the hill faces


def _shift(a, dy, dx):
    """a shifted so out[i, j] = a[i + dy, j + dx] (edge-clamped)."""
    ny, nx = a.shape
    iy = np.clip(np.arange(ny) + dy, 0, ny - 1); ix = np.clip(np.arange(nx) + dx, 0, nx - 1)
    return a[np.ix_(iy, ix)]


def sky_view(H, cell, n_dir=16, steps=(1, 2, 3, 4, 6, 8, 11, 15, 20, 27, 36, 48, 64)):
    """Sky-view factor (0..1) by horizon scanning: mean over azimuths of 1 - sin(horizon angle)."""
    acc = np.zeros_like(H)
    for k in range(n_dir):
        a = 2 * math.pi * k / n_dir
        dx, dy = math.cos(a), math.sin(a)
        hmax = np.zeros_like(H)
        for st in steps:
            ox, oy = int(round(dx * st)), int(round(dy * st))
            if ox == 0 and oy == 0:
                continue
            dist = cell * math.hypot(ox, oy)
            hmax = np.maximum(hmax, (_shift(H, oy, ox) - H) / dist)
        acc += 1 - np.sin(np.arctan(hmax))
    return acc / n_dir


def relief_grid(H, gx, gy, cell, hollow, convex):
    svf = sky_view(H, cell)
    n = np.stack([-gx, -gy, np.ones_like(gx)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    L = np.array(RELIEF_L) / np.linalg.norm(RELIEF_L)
    nl = np.clip(n @ L, 0, 1)
    r = np.clip(svf, 0.2, 1) ** RELIEF_SVF * (1 + RELIEF_DIR * (nl - 0.80)) * (1 + 0.30 * convex - 0.35 * hollow)
    r = np.clip(r, 0.25, 2.0)
    # normalise on the visible hill faces (1.7-2.7 km, within the view)
    X = FLOW_X[0] + (np.arange(H.shape[1]) + 0.5) * cell
    Y = FLOW_Y[0] + (np.arange(H.shape[0]) + 0.5) * cell
    XX, YY = np.meshgrid(X, Y)
    face = (YY > 1700) & (YY < 2700) & (np.abs(np.arctan2(XX, YY)) < 0.5) & (H > 60)
    r = r / np.exp(np.log(r[face]).mean())
    return np.clip(r ** RELIEF_GAMMA, 0.25, 2.2)


def sample_grid(name, x, y):
    g = landscape_grids(); G = g[name]
    fx = (np.asarray(x) - FLOW_X[0]) / FLOW_CELL - 0.5
    fy = (np.asarray(y) - FLOW_Y[0]) / FLOW_CELL - 0.5
    ny, nx = G.shape
    x0 = np.clip(np.floor(fx).astype(int), 0, nx - 2); y0 = np.clip(np.floor(fy).astype(int), 0, ny - 2)
    tx = np.clip(fx - x0, 0, 1); ty = np.clip(fy - y0, 0, 1)
    return ((G[y0, x0] * (1 - tx) + G[y0, x0 + 1] * tx) * (1 - ty)
            + (G[y0 + 1, x0] * (1 - tx) + G[y0 + 1, x0 + 1] * tx) * ty)


def hill_oaks(seed=7):
    """Scattered individual oaks on the open hills: clustered near ravines,
    sparse on the open grass. Returns (N, 3) array of x, y, canopy radius."""
    if 'oaks' in _grids:
        return _grids['oaks']
    rng = np.random.default_rng(seed)
    n = 60000
    x = rng.uniform(MACRO_X[0], MACRO_X[1], n); y = rng.uniform(700, 4300, n)
    nw = sample_grid('near_wood', x, y); w = sample_grid('wood', x, y)
    h = T.height(x, y)
    on_hill = T.smoothstep(25, 60, h) * T.smoothstep(0.99, 0.9, h / (T.ridge_height(x) + 1e-3))
    # oak savanna: trees gather near the ravine woodland; open grass keeps only a rare one
    sub = sample_grid('sub', x, y)
    p = (0.002 + 0.12 * nw ** 1.6) * (1 - w) * on_hill * (1 - 0.8 * sub)
    keep = rng.random(n) < p
    r = rng.uniform(2.0, 5.5, keep.sum()) * rng.choice([0.7, 1.0, 1.0, 1.25], keep.sum())
    _grids['oaks'] = np.stack([x[keep], y[keep], r], -1)
    return _grids['oaks']


def macro_albedo(x, y, fine=True, fields=None):
    """Linear albedo (N, 3) of the landscape seen from afar at world (x, y)."""
    x = np.asarray(x, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    n = lambda s, o=4, sd=0: T.fbm(x / s, y / s, o, seed=sd)  # noqa: E731
    wood = sample_grid('wood', x, y)
    near_wood = sample_grid('near_wood', x, y)
    slope = sample_grid('slope', x, y)
    hollow = sample_grid('hollow', x, y)
    h = sample_grid('H', x, y)

    # --- grass: broad soft patches of gold / dull brown / pale straw
    g1 = n(520, 4, 101) * 0.5 + 0.5
    g2 = n(160, 4, 102) * 0.5 + 0.5
    col = GRASS_GOLD[None] * (1 - g1[:, None]) + GRASS_DULL[None] * g1[:, None]
    col = col * (1 - 0.35 * g2[:, None]) + GRASS_PALE[None] * 0.35 * g2[:, None]
    if fine:
        # grass texture visible from afar: mottling, mowing-like streaks down the slope
        col *= (0.90 + 0.20 * (n(28, 3, 103) * 0.5 + 0.5))[:, None]
        col *= (0.88 + 0.24 * (n(7, 2, 141) * 0.5 + 0.5))[:, None]      # grass grain
        col *= (0.93 + 0.14 * (n(70, 3, 112) * 0.5 + 0.5))[:, None]
        streak = T.fbm(x / 14.0, y / 90.0, 3, seed=113) * 0.5 + 0.5
        col *= (0.95 + 0.10 * streak)[:, None]
    # v4: relief (sky view, slope toward the bright western sky, crest/hollow curvature). Lit faces
    # take the warm afterglow (golden straw), shaded ones the cool sky: rel ** (1 + RELIEF_WARM)
    rel = sample_grid('relief', x, y)[:, None]
    col *= rel ** (1.0 + np.array(RELIEF_WARM)[None])
    # height haze (post.py) leaves the upper hill with about half of v3's lavender airlight; the
    # photo's grass reads lavender-brown, so it is shifted toward that with height (grass only:
    # scrub and oaks stay dark olive)
    wz = T.smoothstep(HILL_TINT_Z[0], HILL_TINT_Z[1], h)[:, None]
    col *= 1.0 + (np.array(HILL_TINT)[None] - 1.0) * wz
    col = col * (1 - 0.10 * near_wood[:, None]) + GRASS_DULL[None] * 0.10 * near_wood[:, None]

    # --- gully scrub: follows the drainage lines (rills) and the ravine folds, with
    # ragged, patchy edges; plus sparse coyote-brush patches on steep faces
    gs = sample_grid('scrub', x, y)
    if fine:
        gs = gs * (0.75 + 0.5 * (n(22, 3, 108) * 0.5 + 0.5)) + 0.22 * n(30, 3, 105) * gs
    patch_f = 0.4 * np.clip((slope - 18) / 14, 0, 1) + 0.35 * near_wood + 0.6 * n(260, 4, 104) - 0.62
    if fine:
        patch_f = patch_f + 0.15 * n(40, 3, 109)
    # v4: the broad soft coyote-brush patches read as camouflage blotches from 2 km; only rare,
    # small ones remain (the photo's dark marks are gully strokes and single oaks)
    scrub = np.maximum(T.smoothstep(0.40, 0.75, gs), 0.35 * T.smoothstep(0.18, 0.32, patch_f)) * T.smoothstep(25, 60, h)
    scrub = scrub * (1 - sample_grid('sub', x, y))
    col = col * (1 - scrub[:, None]) + SCRUB[None] * scrub[:, None]

    # --- oak / bay woodland in the big ravines, with ragged edges
    edge = 0.0 if not fine else 0.18 * n(38, 3, 107)
    woodm = T.smoothstep(0.32, 0.55, wood + edge + 0.1 * n(140, 3, 106))
    col = col * (1 - woodm[:, None]) + OAK[None] * woodm[:, None]

    # --- the suburb on the lower slopes: irrigated/shaded yards, hedges and canopy
    # between the houses (olive-dark), not open dry grass
    import placement as _P
    edge = _P.hood_edge_y(x)
    suburb = suburb_mask(x, y, h)
    # yards and lots: irrigated olive lawns and shrubs mixed with dry straw lots (photo's hillside)
    green = np.array([0.085, 0.095, 0.05]) * (0.8 + 0.4 * (n(40, 3, 120) * 0.5 + 0.5))[:, None]
    dry = GRASS_DULL[None] * 1.05 * (0.85 + 0.3 * (n(23, 3, 123) * 0.5 + 0.5))[:, None]
    wet = T.smoothstep(-0.25, 0.25, n(55, 3, 124) + 0.35 * (1 - T.smoothstep(900, 1500, y)))[:, None]
    yard = green * wet + dry * (1 - wet)
    col = col * (1 - 0.85 * suburb[:, None]) + yard * 0.85 * suburb[:, None]
    # lower hill above the subdivision: oak woodland with grassy openings, thinning upward
    top = _P.lw_top(x)
    lw = T.smoothstep(edge - 30, edge + 50, y) * T.smoothstep(top + 60, top - 160, y)
    lw = lw * T.smoothstep(-0.35, 0.15, n(110, 4, 121) + 0.25 * T.smoothstep(top, edge, y))
    if fine:
        lw = lw * T.smoothstep(0.15, 0.5, 0.5 + 0.5 * n(26, 3, 122) + 0.35 * lw)
    col = col * (1 - lw[:, None]) + OAK[None] * 1.1 * lw[:, None]

    # --- slope darkening (eroded, shadowed faces read darker even at dusk)
    col *= (1.0 - 0.15 * np.clip((slope - 20) / 25, 0, 1))[:, None]
    return np.clip(col, 0.0, 1.0)


def _splat_oaks(img, xs, ys):
    """Paint individual hill oaks (dark crown + soft shadow halo) into the texture."""
    oaks = hill_oaks()
    h, w, _ = img.shape
    px_m = (MACRO_X[1] - MACRO_X[0]) / w
    py_m = (MACRO_Y[1] - MACRO_Y[0]) / h
    for ox, oy, r in oaks:
        cx = (ox - MACRO_X[0]) / px_m - 0.5; cy = (MACRO_Y[1] - oy) / py_m - 0.5
        rx = r / px_m; ry = r / py_m
        x0, x1 = int(cx - 1.7 * rx) - 1, int(cx + 1.7 * rx) + 2
        y0, y1 = int(cy - 1.7 * ry) - 1, int(cy + 1.7 * ry) + 2
        if x1 < 0 or y1 < 0 or x0 >= w or y0 >= h:
            continue
        x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, w), min(y1, h)
        gx, gy = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
        d = np.hypot((gx - cx) / rx, (gy - cy) / ry)
        crown = np.clip(2.2 * (1.0 - d), 0, 1)[..., None]           # crisp crown, no blurred halo
        shade = np.clip(1.5 - d, 0, 0.5)[..., None] * (gy > cy)[..., None]   # small cast shadow downslope
        patch = img[y0:y1, x0:x1]
        patch *= 1 - 0.25 * shade
        img[y0:y1, x0:x1] = patch * (1 - crown) + OAK[None, None] * 1.15 * crown


def _splat_rills(img, seed=17):
    """Paint the drainage network (D8 flow lines, every channel above ~0.05 ha) as narrow,
    continuous scrub strips. From the viewer the hill face is seen almost edge-on, so only
    thin lines that run the whole face read as the photo's dark downslope gully streaks;
    area masks sampled from the 8 m grid came out as broad horizontal blobs."""
    g = landscape_grids()
    h, w, _ = img.shape
    px_m = (MACRO_X[1] - MACRO_X[0]) / w
    py_m = (MACRO_Y[1] - MACRO_Y[0]) / h
    loga = g['loga'].ravel(); rec = g['rec'].ravel(); ok = g['rill_ok'].ravel()
    X = g['X'].ravel(); Y = g['Y'].ravel()
    rng = np.random.default_rng(seed)
    jit = rng.uniform(-0.38, 0.38, (X.size, 2)) * FLOW_CELL        # break the D8 grid alignment
    sel = np.where((loga > 3.05) & (rec >= 0) & (ok > 0.05))[0]   # v4: only the main gullies
    j = rec[sel]
    x0 = X[sel] + jit[sel, 0]; y0 = Y[sel] + jit[sel, 1]
    x1 = X[j] + jit[j, 0]; y1 = Y[j] + jit[j, 1]
    st = np.clip((loga[sel] - 3.0) / 1.5, 0, 1) * ok[sel]           # catchment -> strength / width
    t = np.linspace(0.0, 1.0, 9)[None, :]
    px = (x0[:, None] * (1 - t) + x1[:, None] * t - MACRO_X[0]) / px_m
    py = (MACRO_Y[1] - (y0[:, None] * (1 - t) + y1[:, None] * t)) / py_m
    ci = np.clip(px.astype(int).ravel(), 0, w - 1); ri = np.clip(py.astype(int).ravel(), 0, h - 1)
    stv = np.repeat(st, t.size)
    # stamp discs: every rill ~5 m wide, growing to ~14 m on the big channels (1 px = 1.6 x 2.1 m)
    scrub_m = np.zeros((h, w)); wood_m = np.zeros((h, w))
    for dy in range(-3, 4):
        for dx in range(-4, 5):
            rr = math.hypot(dx / 1.0, dy * py_m / px_m)
            reach = 0.9 + 2.2 * stv                      # disc radius in x-pixels
            v = np.clip(reach - rr + 0.5, 0, 1)
            m = v > 0
            np.maximum.at(scrub_m, (np.clip(ri[m] + dy, 0, h - 1), np.clip(ci[m] + dx, 0, w - 1)), v[m])
            vw = np.clip((stv - 0.45) * 2.5, 0, 1) * v
            mw = vw > 0
            np.maximum.at(wood_m, (np.clip(ri[mw] + dy, 0, h - 1), np.clip(ci[mw] + dx, 0, w - 1)), vw[mw])
    scrub_m = _blur(scrub_m, 1); wood_m = _blur(wood_m, 1)
    xs = MACRO_X[0] + (np.arange(w) + 0.5) * px_m
    ys = MACRO_Y[1] - (np.arange(h) + 0.5) * py_m
    for r0 in range(0, h, 256):
        Xg, Yg = np.meshgrid(xs, ys[r0:r0 + 256])
        rag = 0.3 + 1.15 * (T.fbm(Xg / 9.0, Yg / 13.0, 3, seed=131) * 0.5 + 0.5)   # broken into scrub clumps
        m = T.smoothstep(0.3, 0.8, scrub_m[r0:r0 + 256] * rag)[..., None]
        mw = T.smoothstep(0.25, 0.7, wood_m[r0:r0 + 256] * rag)[..., None]
        band = img[r0:r0 + 256]
        band = band * (1 - m) + SCRUB[None, None] * m
        img[r0:r0 + 256] = band * (1 - mw) + OAK[None, None] * mw


def _bilinear(grid, out_h, out_w):
    gh, gw = grid.shape
    ys = (np.arange(out_h) + 0.5) / out_h * gh - 0.5
    xs = (np.arange(out_w) + 0.5) / out_w * gw - 0.5
    y0 = np.clip(np.floor(ys).astype(int), 0, gh - 2); x0 = np.clip(np.floor(xs).astype(int), 0, gw - 2)
    ty = np.clip(ys - y0, 0, 1)[:, None]; tx = np.clip(xs - x0, 0, 1)[None, :]
    a = grid[np.ix_(y0, x0)]; b = grid[np.ix_(y0, x0 + 1)]
    c = grid[np.ix_(y0 + 1, x0)]; d = grid[np.ix_(y0 + 1, x0 + 1)]
    return (a * (1 - tx) + b * tx) * (1 - ty) + (c * (1 - tx) + d * tx) * ty


def paint_macro_texture(name='hills_macro.png', force=False):
    path = C.tex_path(name)
    if path.exists() and not force:
        return path
    w, h = MACRO_RES
    xs = MACRO_X[0] + (np.arange(w) + 0.5) / w * (MACRO_X[1] - MACRO_X[0])
    ys = MACRO_Y[1] - (np.arange(h) + 0.5) / h * (MACRO_Y[1] - MACRO_Y[0])  # row 0 = far edge
    out = np.zeros((h, w, 3), np.float32)
    band = 256
    for r0 in range(0, h, band):
        X, Y = np.meshgrid(xs, ys[r0:r0 + band])
        out[r0:r0 + band] = macro_albedo(X.ravel(), Y.ravel()).reshape(X.shape + (3,))
    _splat_rills(out)
    _splat_oaks(out, xs, ys)
    C.save_image(name, C.linear_to_srgb(np.clip(out, 0, 1)))
    return path


def macro_uv(x, y):
    u = (np.asarray(x) - MACRO_X[0]) / (MACRO_X[1] - MACRO_X[0])
    v = (np.asarray(y) - MACRO_Y[0]) / (MACRO_Y[1] - MACRO_Y[0])
    return np.stack([u, v], -1)


# =============================================================== polar terrain
# Per band: (name, r_min, r_max, radial growth, deg step front |a|<60, side |a|<110, back)
BANDS = [
    ('Vacant lot ground', 0.9, NEAR_R, 0.06, 1.0, 2.0, 5.0),
    ('Neighbourhood ground', NEAR_R, MID_R, 0.04, 0.6, 1.5, 5.0),
    ('Rolling golden hills', MID_R, 5600.0, 0.05, 0.3, 0.8, 4.0),  # stays inside the 6 km sky dome
]


def _radii(r0, r1, growth):
    radii = [r0]
    while radii[-1] < r1:
        radii.append(min(radii[-1] * (1 + growth), r1) if radii[-1] * (1 + growth) < r1 * 1.001 else r1)
        if radii[-1] == r1:
            break
    return np.array(radii)


def _angles(front, side, back):
    """Azimuths (0 = +Y), dense across the front, coarse behind."""
    out = []
    a = -math.pi
    while a < math.pi - 1e-9:
        out.append(a)
        step = front if abs(a) < math.radians(60) else side if abs(a) < math.radians(110) else back
        a += math.radians(step)
    return np.array(out)


def build_terrain_meshes(materials: dict, col=None):
    """Create the three terrain objects. ``materials`` keys: dirt, dry_grass, hills.

    Each distance band is its own camera-centred polar grid. Bands overlap by
    one ring that is dropped below ground (a skirt), hiding T-junction cracks.
    """
    objs = {}
    for name, rlo, rhi, growth, fs, ss, bs in BANDS:
        radii = _radii(rlo, rhi, growth)
        if rlo > 1.0:  # skirt ring inside the previous band
            radii = np.r_[rlo * (1 - growth), radii]
        angs = _angles(fs, ss, bs)
        R, A = np.meshgrid(radii, angs, indexing='ij')
        X = R * np.sin(A); Y = R * np.cos(A)
        Z = T.height(X, Y)
        if rlo > 1.0:
            Z[0] -= 0.25 + 0.004 * rlo
        nr, na = R.shape
        sub = np.arange(nr * na).reshape(nr, na)
        verts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], -1)
        a = sub[:-1, :]; b = np.roll(sub[:-1, :], -1, axis=1)
        c = np.roll(sub[1:, :], -1, axis=1); d = sub[1:, :]
        quads = np.stack([a, b, c, d], -1).reshape(-1, 4)
        if rlo <= 1.0:  # close the hole under the camera with a fan
            centre = len(verts)
            verts = np.vstack([verts, [[0.0, 0.0, float(T.height(0.0, 0.0))]]])
            ring0 = sub[0]
            fan = np.stack([np.full(na, centre), np.roll(ring0, -1), ring0, np.full(na, centre)], -1)
            quads = np.vstack([quads, fan])
        # face centres decide the material
        fc = verts[quads].mean(1)
        road_edge = T.road_center_y(fc[:, 0]) - T.ROAD_HALF_WIDTH - 0.2
        lot = fc[:, 1] < road_edge
        in_macro = ((fc[:, 0] > MACRO_X[0] + 50) & (fc[:, 0] < MACRO_X[1] - 50) &
                    (fc[:, 1] > MACRO_Y[0] + 50) & (fc[:, 1] < MACRO_Y[1] - 50))
        use_macro = in_macro & (np.hypot(fc[:, 0], fc[:, 1]) > MID_R * 0.9)
        mat_idx = np.zeros(len(quads), np.int32)
        keys = []
        for key, mask in (('dirt', lot), ('dry_grass', ~lot & ~use_macro), ('hills', ~lot & use_macro)):
            if mask.any():
                mat_idx[mask] = len(keys); keys.append(key)
        mats = [materials[k] for k in keys]
        # UVs: tiling (metres / tile) for dirt+grass, macro planar for hills
        loop_v = quads.ravel()
        lx, ly = verts[loop_v, 0], verts[loop_v, 1]
        tiles = np.array([materials.get('_tile_' + k, 4.0) for k in keys])
        uv_tile = np.stack([lx, ly], -1) / np.repeat(tiles[mat_idx], 4)[:, None]
        is_mac = np.repeat(np.array([k == 'hills' for k in keys])[mat_idx], 4)
        uvs = np.where(is_mac[:, None], macro_uv(lx, ly), uv_tile)
        me = C.mesh_from_arrays(name, verts, quads.tolist(), uvs=uvs, material_indices=mat_idx,
                                materials=mats, smooth=True)
        # macro tint for the tiling materials: low-pass landscape colour / texture mean
        tint = macro_albedo(verts[:, 0], verts[:, 1], fine=False)
        grass_mean = materials.get('_mean_dry_grass', np.array([0.25, 0.19, 0.12]))
        vt = tint / grass_mean[None]
        near_lot = verts[:, 1] < T.road_center_y(verts[:, 0]) - T.ROAD_HALF_WIDTH + 1.0
        vt[near_lot] = 1.0 + 0.12 * T.fbm(verts[near_lot, 0] / 7, verts[near_lot, 1] / 7, 3, seed=55)[:, None]
        vt = np.clip(vt, 0.35, 1.6)
        ca = me.color_attributes.new('tint', 'FLOAT_COLOR', 'POINT')
        rgba = np.concatenate([vt, np.ones((len(vt), 1))], 1).astype(np.float32)
        ca.data.foreach_set('color', rgba.ravel())
        obj = C.object_from_mesh(name, me, col)
        objs[name] = obj
    return objs


# ===================================================================== road
# Road paint (photo: a stop bar and a lane line on the far lane, left of the view centre).
# Painted strips are faces of the road ribbon itself (coplanar, no decal z-fighting).
STOP_BAR_X = (-6.3, -5.85)            # 45 cm stop bar across the far lane (photo: left edge of frame)
LANE_LINE_X = (-75.0, -6.3)           # 15 cm white line ending at the stop bar
ROAD_MAT_ASPHALT, ROAD_MAT_PAINT, ROAD_MAT_GUTTER = 0, 1, 2


def build_road(materials: dict, col=None, x_range=(-420.0, 420.0)):
    """Asphalt ribbon following the curving road centre (with painted markings and a
    concrete gutter pan on the near edge), plus the far curb."""
    xs = [x_range[0]]
    while xs[-1] < x_range[1]:
        xs.append(xs[-1] + float(np.clip(abs(xs[-1]) * 0.03, 0.8, 8.0)))
    xs = np.unique(np.r_[xs, STOP_BAR_X, LANE_LINE_X])
    yc = T.road_center_y(xs)
    dy = np.gradient(yc, xs)
    tang = np.stack([np.ones_like(xs), dy], -1); tang /= np.linalg.norm(tang, axis=1, keepdims=True)
    nrm = np.stack([-tang[:, 1], tang[:, 0]], -1)          # points to +Y (far side)
    hw = T.ROAD_HALF_WIDTH
    # near gutter pan | asphalt ... | lane line | asphalt | gutter lip (last = lip)
    across = np.array([-hw - 0.15, -hw + 0.32, -hw * 0.5, 0.0, hw * 0.5, hw - 1.3, hw - 1.15, hw - 0.45, hw])
    pts = (np.stack([xs, yc], -1)[:, None, :] + nrm[:, None, :] * across[None, :, None])
    z = T.height(pts[..., 0], pts[..., 1]) + 0.035
    z[:, -1] -= 0.04  # gutter
    z[:, 0] += 0.01   # near gutter pan sits a touch proud of the asphalt edge
    verts = np.concatenate([pts, z[..., None]], -1).reshape(-1, 3)
    nx, na = len(xs), len(across)
    faces, mat_idx = [], []
    s = np.cumsum(np.r_[0, np.hypot(np.diff(xs), np.diff(yc))])
    uvs = []
    tiles = {ROAD_MAT_ASPHALT: materials.get('_tile_asphalt', 6.0), ROAD_MAT_PAINT: materials.get('_tile_asphalt', 6.0),
             ROAD_MAT_GUTTER: materials.get('_tile_concrete', 2.0)}
    for i in range(nx - 1):
        xm = 0.5 * (xs[i] + xs[i + 1])
        for j in range(na - 1):
            m = ROAD_MAT_ASPHALT
            if j == 0:
                m = ROAD_MAT_GUTTER
            elif STOP_BAR_X[0] <= xm <= STOP_BAR_X[1] and 3 <= j <= 6:
                m = ROAD_MAT_PAINT
            elif j == 5 and LANE_LINE_X[0] <= xm <= LANE_LINE_X[1]:
                m = ROAD_MAT_PAINT
            q = (i * na + j, (i + 1) * na + j, (i + 1) * na + j + 1, i * na + j + 1)
            faces.append(q); mat_idx.append(m)
            for (ii, jj) in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)):
                uvs.append((s[ii] / tiles[m], across[jj] / tiles[m]))
    paint = materials.get('road_paint')
    if paint is None:
        paint = C.pbr_material('Road paint', base_color=(0.50, 0.50, 0.48), vertex_color='tint',
                               normal_tex='ground_asphalt_normal.png', normal_strength=0.6, roughness=0.82)
        materials['road_paint'] = paint
    road = C.mesh_from_arrays('Winding neighborhood road', verts, faces, uvs=np.array(uvs), material_indices=mat_idx,
                              materials=[materials['asphalt'], paint, materials['concrete']], smooth=True)
    _flat_tint(road, domain='CORNER')
    road_obj = C.object_from_mesh('Winding neighborhood road', road, col)

    # far-side concrete curb (15 cm) and a 1.2 m strip of concrete apron
    prof = np.array([[hw, -0.04], [hw + 0.02, 0.13], [hw + 0.17, 0.15], [hw + 0.17, 0.10], [hw + 1.4, 0.08], [hw + 1.6, -0.25]])
    cp = np.stack([xs, yc], -1)[:, None, :] + nrm[:, None, :] * prof[None, :, 0, None]
    cz = T.height(np.stack([xs, yc], -1)[:, None, 0] + nrm[:, None, 0] * hw,
                  np.stack([xs, yc], -1)[:, None, 1] + nrm[:, None, 1] * hw) + 0.035 + prof[None, :, 1]
    cverts = np.concatenate([cp, cz[..., None]], -1).reshape(-1, 3)
    npf = len(prof)
    cfaces, cuvs = [], []
    ctile = materials.get('_tile_concrete', 2.0)
    acc = np.r_[0, np.cumsum(np.hypot(np.diff(prof[:, 0]), np.diff(prof[:, 1])))]
    for i in range(nx - 1):
        for j in range(npf - 1):
            cfaces.append((i * npf + j, (i + 1) * npf + j, (i + 1) * npf + j + 1, i * npf + j + 1))
            for (ii, jj) in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)):
                cuvs.append((s[ii] / ctile, acc[jj] / ctile))
    curb = C.mesh_from_arrays('Road curb', cverts, cfaces, uvs=np.array(cuvs),
                              materials=[materials['concrete']], smooth=False)
    _flat_tint(curb)
    curb_obj = C.object_from_mesh('Road curb', curb, col)
    return road_obj, curb_obj


def _flat_tint(me, rgb=(1.0, 1.0, 1.0), domain='POINT'):
    ca = me.color_attributes.get('tint') or me.color_attributes.new('tint', 'FLOAT_COLOR', domain)
    rgba = np.tile(np.array([*rgb, 1.0], np.float32), len(ca.data))
    ca.data.foreach_set('color', rgba)
