"""Distance haze (aerial perspective), identical in Blender and three.js.

    haze(d) = HAZE_MAX * (1 - exp(-(d - HAZE_NEAR) / HAZE_SCALE)),  d = camera distance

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
HAZE_MAX = 0.10                         # asymptotic haze fraction
HAZE_SCALE = 600.0                      # metres; e-folding distance of the haze build-up
MIST_DEPTH = 20000.0                    # linear Mist pass range (never saturates in the scene)
# v2-compatible linear-fog far plane (kept in the extras for older viewers)
HAZE_FAR = HAZE_NEAR + (2500.0 - HAZE_NEAR) / HAZE_MAX


def haze_params() -> dict:
    return {'color_srgb': HAZE_COLOR_SRGB, 'near': HAZE_NEAR, 'far': HAZE_FAR,
            'max': HAZE_MAX, 'scale': HAZE_SCALE}


def setup_haze(scene=None, sky_obj=None, enabled: bool = True):
    scene = scene or bpy.context.scene
    world = scene.world
    world.mist_settings.start = HAZE_NEAR
    world.mist_settings.depth = MIST_DEPTH
    world.mist_settings.falloff = 'LINEAR'
    vl = scene.view_layers[0]
    vl.use_pass_mist = True
    vl.use_pass_object_index = True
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
    L.new(mul.outputs[0], mix.inputs['Factor'])
    L.new(rl.outputs['Image'], mix.inputs['A'])
    L.new(mix.outputs['Result'], out.inputs[0])
    if not enabled:
        mix.inputs['Factor'].default_value = 0.0
        ng.links.remove(mix.inputs['Factor'].links[0])
    scene.compositing_node_group = ng
    return ng
