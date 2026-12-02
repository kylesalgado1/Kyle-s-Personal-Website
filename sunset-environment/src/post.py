"""Distance haze (aerial perspective), identical in Blender and three.js.

    haze(d, z) = HAZE_MAX * (1 - exp(-(d - HAZE_NEAR) / HAZE_SCALE)) * g(z),  d = camera distance
    g(z) = (1 - exp(-u)) / u,  u = max(z - HAZE_Z0, 0) / HAZE_HSCALE   (z = world height of the point)

v4: g(z) is the mean density along the ray of a haze layer that thins exponentially with height
(scale HAZE_HSCALE): at dusk the haze pools in the valley under the inversion. The suburb on the
valley floor keeps nearly v3's haze, while the hill faces 150-250 m up get about half, which lets
them keep the photo's light/shade contrast (its darkest hill pixels are darker than v3's 10% haze
floor alone).

v3: a saturating curve instead of v2's linear fog. The far hills keep about the same
haze (~10% at 2.4 km), but the neighbourhood at 300-1000 m gets 3-8% instead of
1-4%, so distant roofs and trees lose saturation and lift toward lavender as in the
photo. Blender: the Mist pass (linear, start HAZE_NEAR, depth MIST_DEPTH) is mapped
through the curve in the 'Aerial haze' compositor group, masked so the sky dome
itself is not hazed. three.js: web/main.js overrides the fog chunk with the same
formula, reading the numbers from the GLB's sky-dome extras.
"""
from __future__ import annotations

import bpy

import common as C

HAZE_COLOR_SRGB = (0.74, 0.60, 0.66)   # pink-lavender horizon tone
HAZE_NEAR = 120.0                       # metres; no haze in the foreground
HAZE_MAX = 0.11                         # asymptotic haze fraction (valley floor)
HAZE_SCALE = 600.0                      # metres; e-folding distance of the haze build-up
HAZE_HSCALE = 130.0                     # metres; e-folding height of the haze layer (v4)
HAZE_Z0 = 0.0                           # metres; base of the haze layer (the viewer's lot / valley floor)
MIST_DEPTH = 20000.0                    # linear Mist pass range (never saturates in the scene)
# v2-compatible linear-fog far plane (kept in the extras for older viewers)
HAZE_FAR = HAZE_NEAR + (2500.0 - HAZE_NEAR) / HAZE_MAX


def haze_params() -> dict:
    return {'color_srgb': HAZE_COLOR_SRGB, 'near': HAZE_NEAR, 'far': HAZE_FAR,
            'max': HAZE_MAX, 'scale': HAZE_SCALE, 'hscale': HAZE_HSCALE, 'z0': HAZE_Z0}


def setup_haze(scene=None, sky_obj=None, enabled: bool = True, lens: bool = True):
    scene = scene or bpy.context.scene
    world = scene.world
    world.mist_settings.start = HAZE_NEAR
    world.mist_settings.depth = MIST_DEPTH
    world.mist_settings.falloff = 'LINEAR'
    vl = scene.view_layers[0]
    vl.use_pass_mist = True
    vl.use_pass_object_index = True
    vl.use_pass_position = True
    if sky_obj is not None:
        sky_obj.pass_index = 1
    ng = bpy.data.node_groups.get('Aerial haze') or bpy.data.node_groups.new('Aerial haze', 'CompositorNodeTree')
    ng.nodes.clear()
    if not ng.interface.items_tree:
        ng.interface.new_socket('Image', in_out='OUTPUT', socket_type='NodeSocketColor')
    rl = ng.nodes.new('CompositorNodeRLayers'); rl.location = (-600, 0)
    idm = ng.nodes.new('CompositorNodeIDMask'); idm.location = (-350, -250)
    idm.inputs['Index'].default_value = 1
    idm.inputs['Anti-Alias'].default_value = True
    inv = ng.nodes.new('ShaderNodeMath'); inv.operation = 'SUBTRACT'; inv.location = (-150, -250)
    inv.inputs[0].default_value = 1.0
    mul = ng.nodes.new('ShaderNodeMath'); mul.operation = 'MULTIPLY'; mul.location = (50, -150)
    mul.use_clamp = True
    # haze = HAZE_MAX * (1 - exp(-mist * MIST_DEPTH / HAZE_SCALE))
    k = ng.nodes.new('ShaderNodeMath'); k.operation = 'MULTIPLY'; k.location = (-350, 0)
    k.inputs[1].default_value = -MIST_DEPTH / HAZE_SCALE
    ex = ng.nodes.new('ShaderNodeMath'); ex.operation = 'EXPONENT'; ex.location = (-200, 0)
    om = ng.nodes.new('ShaderNodeMath'); om.operation = 'SUBTRACT'; om.location = (-50, 0)
    om.inputs[0].default_value = 1.0
    hm = ng.nodes.new('ShaderNodeMath'); hm.operation = 'MULTIPLY'; hm.location = (-50, -100)
    hm.inputs[1].default_value = HAZE_MAX
    # height factor g(z) = (1 - exp(-u)) / u, u = max(z - Z0, 0) / HSCALE (clamped away from 0)
    sep = ng.nodes.new('ShaderNodeSeparateXYZ'); sep.location = (-600, -450)
    hu = ng.nodes.new('ShaderNodeMath'); hu.operation = 'MULTIPLY_ADD'; hu.location = (-400, -450)
    hu.inputs[1].default_value = 1.0 / HAZE_HSCALE; hu.inputs[2].default_value = -HAZE_Z0 / HAZE_HSCALE
    hc = ng.nodes.new('ShaderNodeMath'); hc.operation = 'MAXIMUM'; hc.location = (-250, -450)
    hc.inputs[1].default_value = 1e-3
    hn = ng.nodes.new('ShaderNodeMath'); hn.operation = 'MULTIPLY'; hn.location = (-100, -450)
    hn.inputs[1].default_value = -1.0
    he = ng.nodes.new('ShaderNodeMath'); he.operation = 'EXPONENT'; he.location = (50, -450)
    h1 = ng.nodes.new('ShaderNodeMath'); h1.operation = 'SUBTRACT'; h1.location = (200, -450)
    h1.inputs[0].default_value = 1.0
    hg = ng.nodes.new('ShaderNodeMath'); hg.operation = 'DIVIDE'; hg.location = (350, -450)
    hmul = ng.nodes.new('ShaderNodeMath'); hmul.operation = 'MULTIPLY'; hmul.location = (150, -250)
    hmul.use_clamp = True
    mix = ng.nodes.new('ShaderNodeMix'); mix.data_type = 'RGBA'; mix.blend_type = 'MIX'; mix.location = (250, 0)
    lin = C.srgb_to_linear(HAZE_COLOR_SRGB)
    mix.inputs['B'].default_value = (float(lin[0]), float(lin[1]), float(lin[2]), 1.0)
    out = ng.nodes.new('NodeGroupOutput'); out.location = (450, 0)
    L = ng.links
    L.new(rl.outputs['Object Index'], idm.inputs['ID value'])
    L.new(idm.outputs[0], inv.inputs[1])
    L.new(rl.outputs['Mist'], k.inputs[0])
    L.new(k.outputs[0], ex.inputs[0])
    L.new(ex.outputs[0], om.inputs[1])
    L.new(om.outputs[0], hm.inputs[0])
    L.new(hm.outputs[0], mul.inputs[0])
    L.new(inv.outputs[0], mul.inputs[1])
    L.new(rl.outputs['Position'], sep.inputs[0])
    L.new(sep.outputs['Z'], hu.inputs[0])
    L.new(hu.outputs[0], hc.inputs[0])
    L.new(hc.outputs[0], hn.inputs[0])
    L.new(hn.outputs[0], he.inputs[0])
    L.new(he.outputs[0], h1.inputs[1])
    L.new(h1.outputs[0], hg.inputs[0])
    L.new(hc.outputs[0], hg.inputs[1])
    L.new(mul.outputs[0], hmul.inputs[0])
    L.new(hg.outputs[0], hmul.inputs[1])
    L.new(hmul.outputs[0], mix.inputs['Factor'])
    L.new(rl.outputs['Image'], mix.inputs['A'])
    if lens:
        L.new(add_lens(ng, mix.outputs['Result'], rl.outputs['Image']), out.inputs[0])
    else:
        L.new(mix.outputs['Result'], out.inputs[0])
    if not enabled:
        mix.inputs['Factor'].default_value = 0.0
        ng.links.remove(mix.inputs['Factor'].links[0])
    scene.compositing_node_group = ng
    return ng


# ------------------------------------------------------------------------------------- lens (v4)
# A phone camera's look, applied after the haze in linear light (web/main.js does the same):
#   0. optical softness: LENS_SOFTEN in [0, 2] mixes in a 3x3 binomial blur ([1 2 1] x [1 2 1] / 16,
#      sigma ~0.71 px; Blender's Filter 'Soften') at factor min(s, 1), then a second pass at s - 1
#      (sigma ~1.0 px at s = 2). Cycles' 1.5 px Blackman-Harris pixels and the denoiser leave every
#      edge and texture crisper than a phone camera's lens, demosaicing and noise reduction do.
#   1. lateral chromatic aberration: red scaled by (1 + LENS_CA) about the centre, blue by (1 - LENS_CA)
#   2. veiling glare: mix(img, gaussian_blur(img, radius VEIL_RADIUS * width), VEIL) - the bright sky
#      bleeds softly over dark silhouettes and lifts the deepest shadows, as in the photo
#   3. vignette: img * (1 - VIGNETTE * r^2), r = 1 at the corners (circular)
#   4. grain: + GRAIN * sqrt(lum) * (n_lum + GRAIN_CHROMA * n_rgb), n uniform in [-1, 1] per pixel
#      (photon-noise-like: about 1.5 sRGB levels across the tonal range)
LENS_SOFTEN = 0.8   # judged at 0, 0.5, 1, 1.5, 2: acceptable ranges 0.75-1.5 / 0.25-1.0 / 0.6-1.3 (realism / detail loss /
                    # edge widths of the photo's in-focus subject and pole); 0.8 sits in all three
LENS_CA = 0.0007
VEIL = 0.045
VEIL_RADIUS = 0.03
VIGNETTE = 0.18
GRAIN = 0.017
GRAIN_CHROMA = 0.4
GRAIN_SEED = 7.0


def lens_params() -> dict:
    return {'soften': LENS_SOFTEN, 'ca': LENS_CA, 'veil': VEIL, 'veil_radius': VEIL_RADIUS, 'vignette': VIGNETTE,
            'grain': GRAIN, 'grain_chroma': GRAIN_CHROMA}


def add_lens(ng, src, ref_image):
    """Append the lens chain to compositor group ``ng``; returns the output socket."""
    N, L = ng.nodes, ng.links
    x0 = 700

    def node(kind, loc, **kw):
        n = N.new(kind); n.location = (x0 + loc[0], loc[1])
        for k, v in kw.items():
            setattr(n, k, v)
        return n

    def math(op, a, b=None, loc=(0, 0), clamp=False):
        n = node('ShaderNodeMath', loc); n.operation = op; n.use_clamp = clamp
        for i, v in enumerate((a, b)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = float(v)
            else:
                L.new(v, n.inputs[i])
        return n.outputs[0]

    def vmath(op, a, b=None, loc=(0, 0), scale=None):
        n = node('ShaderNodeVectorMath', loc); n.operation = op
        for i, v in enumerate((a, b)):
            if v is None:
                continue
            if isinstance(v, tuple):
                n.inputs[i].default_value = v
            else:
                L.new(v, n.inputs[i])
        if scale is not None:
            if isinstance(scale, (int, float)):
                n.inputs['Scale'].default_value = float(scale)
            else:
                L.new(scale, n.inputs['Scale'])
        # scalar results (dot product, length, distance) come out of the 'Value' socket
        return n.outputs['Value'] if op in ('DOT_PRODUCT', 'LENGTH', 'DISTANCE') else n.outputs['Vector']

    # 0. optical softness (grain, added last, stays crisp)
    for k, fac in enumerate((min(LENS_SOFTEN, 1.0), max(LENS_SOFTEN - 1.0, 0.0))):
        if fac <= 0:
            continue
        flt = node('CompositorNodeFilter', (-300 + 120 * k, 250))
        flt.inputs['Type'].default_value = 'Soften'
        flt.inputs['Factor'].default_value = fac
        L.new(src, flt.inputs['Image'])
        src = flt.outputs[0]
    # 1. chromatic aberration
    sep = node('CompositorNodeSeparateColor', (0, 0))
    L.new(src, sep.inputs[0])
    comb = node('CompositorNodeCombineColor', (400, 0))
    for ch, k in (('Red', 1 + LENS_CA), ('Green', 1.0), ('Blue', 1 - LENS_CA)):
        if k == 1.0:
            L.new(sep.outputs[ch], comb.inputs[ch]); continue
        tr = node('CompositorNodeTransform', (200, {'Red': 120, 'Blue': -120}[ch]))
        tr.inputs['Scale'].default_value = k
        tr.inputs['Interpolation'].default_value = 'Bilinear'
        tr.inputs['Extension X'].default_value = 'Extend'
        tr.inputs['Extension Y'].default_value = 'Extend'
        L.new(sep.outputs[ch], tr.inputs['Image'])
        L.new(tr.outputs[0], comb.inputs[ch])
    img = comb.outputs[0]
    # 2. veiling glare
    rel = node('CompositorNodeRelativeToPixel', (400, -300))
    rel.data_type = 'VECTOR'; rel.reference_dimension = 'X'
    rel.inputs[0].default_value = (VEIL_RADIUS, VEIL_RADIUS)
    L.new(ref_image, rel.inputs['Image'])
    blur = node('CompositorNodeBlur', (600, -200))
    blur.inputs['Type'].default_value = 'Gaussian'
    blur.inputs['Extend Bounds'].default_value = False
    L.new(img, blur.inputs['Image'])
    L.new(rel.outputs[0], blur.inputs['Size'])
    veil = node('ShaderNodeMix', (800, 0)); veil.data_type = 'RGBA'; veil.blend_type = 'MIX'
    veil.inputs['Factor'].default_value = VEIL
    L.new(img, veil.inputs['A']); L.new(blur.outputs[0], veil.inputs['B'])
    img = veil.outputs['Result']
    # 3. vignette: r^2 = (x^2 + y^2) / (1 + (H/W)^2) with x in [-1, 1] across the width
    co = node('CompositorNodeImageCoordinates', (600, -500))
    L.new(ref_image, co.inputs['Image'])
    r2 = vmath('DOT_PRODUCT', co.outputs['Uniform'], co.outputs['Uniform'], loc=(800, -500))
    # corner^2 = 1 + (H/W)^2, from the image's own dimensions (hero 16:9, match portrait)
    info = node('CompositorNodeImageInfo', (600, -700))
    L.new(ref_image, info.inputs['Image'])
    dims = node('ShaderNodeSeparateXYZ', (800, -700))
    L.new(info.outputs['Dimensions'], dims.inputs[0])
    asp = math('DIVIDE', dims.outputs['Y'], dims.outputs['X'], loc=(950, -700))
    corner2 = math('MULTIPLY_ADD', asp, asp, loc=(1050, -700))
    corner2.node.inputs[2].default_value = 1.0
    rr = math('DIVIDE', r2, corner2, loc=(1000, -500))
    vig = math('MULTIPLY_ADD', rr, -VIGNETTE, loc=(1150, -500))
    vig.node.inputs[2].default_value = 1.0
    vimg = vmath('SCALE', img, None, loc=(1150, -100), scale=vig)
    # 4. grain
    wn = node('ShaderNodeTexWhiteNoise', (1150, -800)); wn.noise_dimensions = '4D'
    wn.inputs['W'].default_value = GRAIN_SEED
    L.new(co.outputs['Pixel'], wn.inputs['Vector'])
    wl = node('ShaderNodeTexWhiteNoise', (1150, -1000)); wl.noise_dimensions = '4D'
    wl.inputs['W'].default_value = GRAIN_SEED + 31.0
    L.new(co.outputs['Pixel'], wl.inputs['Vector'])
    lum = vmath('DOT_PRODUCT', vimg, (0.2126, 0.7152, 0.0722), loc=(1350, -300))
    sq = math('SQRT', math('MAXIMUM', lum, 0.0, loc=(1450, -300)), loc=(1550, -300))
    amp = math('MULTIPLY', sq, GRAIN, loc=(1650, -300))
    nl = math('MULTIPLY_ADD', wl.outputs['Value'], 2.0, loc=(1350, -1000))
    nl.node.inputs[2].default_value = -1.0
    nc = vmath('MULTIPLY_ADD', wn.outputs['Color'], (2.0, 2.0, 2.0), loc=(1350, -800))
    nc.node.inputs[2].default_value = (-1.0, -1.0, -1.0)
    nmix = vmath('MULTIPLY_ADD', nc, (GRAIN_CHROMA,) * 3, loc=(1550, -800))
    L.new(nl, nmix.node.inputs[2])
    g = vmath('SCALE', nmix, None, loc=(1750, -600), scale=amp)
    outv = vmath('ADD', vimg, g, loc=(1950, -200))
    return outv
