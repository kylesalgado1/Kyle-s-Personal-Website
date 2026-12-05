"""Shared helpers for the turntable / orbit scenes (run inside Blender 5.3).

Angle convention used everywhere (frames, file names, notes): the view angle ``a`` is the camera's azimuth around
the character, 0 = the photo's side (in front of Kyle), 90 = at Kyle's left (his left profile, facing screen left),
180 = behind him, 270 = at his right. Frame f (1..360) shows a = f - 1 degrees.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parents[3] / 'turntable'   # kylemodel/tools/webhair copy: webhair -> tools -> kylemodel -> site
SITE = ROOT.parent
KM = SITE / 'kylemodel'
ENV = SITE / 'sunset-environment'
SCENES = ROOT / 'scenes'
OUT = ROOT / 'out'
BUILD = ROOT / 'build'

# character frame (kylemodel/src/common.py): origin on the ground under the body, -Y = the way Kyle faces
EYE_Z = 1.6577                       # height of the eyes (spec()['eye_mid'][2])
HEAD_AXIS = (0.008, -0.010)          # vertical axis through the middle of the head: the turntable / orbit axis
CHAR_ORIGIN_WORLD = (0.010, 1.400, 0.0)   # where Kyle stands in the environment (common.CHAR_ORIGIN_WORLD)
N_FRAMES = 360
FPS = 24

# the environment orbit: a level circle at eye height around the head's axis; framing by lens shift, never pitch
ORBIT_RADIUS = 1.5                   # m from the head's axis (the photo camera stood 1.39 m from it)
ORBIT_LENS = 45.0                    # mm on a 36 mm wide sensor: 43.6 x 25.4 deg
ORBIT_SHIFT_Y = -0.056               # eyes (= the horizon: the camera is at eye height) 40 % from the top
ORBIT_RES = (1920, 1080)
# what this camera can ever show: elevations -15.1 .. +10.2 deg; ground from 6.1 m (4.6 m beyond Kyle) outward;
# at Kyle's distance z 1.25 .. 1.93 m (the hoodie's hem at z 0.83 never enters the frame)


def orbit_centre():
    return (CHAR_ORIGIN_WORLD[0] + HEAD_AXIS[0], CHAR_ORIGIN_WORLD[1] + HEAD_AXIS[1], EYE_Z)


def orbit_camera(name='Orbit camera', collection=None):
    """The delivery orbit camera with its animated rig (frames 1..360, a = frame - 1)."""
    cam = eye_level_camera(name, ORBIT_LENS, shift_y=ORBIT_SHIFT_Y, collection=collection)
    rig = animate_orbit(cam, ORBIT_RADIUS, orbit_centre())
    return cam, rig


def log(msg):
    print(f'[tt] {msg}', flush=True)


def argv():
    return sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []


def enable_gpu(scene=None):
    scene = scene or bpy.context.scene
    prefs = bpy.context.preferences.addons['cycles'].preferences
    prefs.compute_device_type = 'METAL'
    prefs.get_devices()
    for d in prefs.devices:
        d.use = True
    scene.cycles.device = 'GPU'


def append_character(blend=None, name='Kyle'):
    """Append every KM_ object of a kylemodel .blend into a new collection of the current scene."""
    blend = Path(blend or KM / 'kylemodel.blend')
    with bpy.data.libraries.load(str(blend), link=False) as (src, dst):
        dst.objects = [n for n in src.objects if n.startswith('KM_')]
    col = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(col)
    for o in dst.objects:
        if o is not None:
            col.objects.link(o)
    return col


def character_root(col, name='Kyle root', location=(0.0, 0.0, 0.0)):
    """Parent every parentless object of the collection to one empty placed at the turntable axis."""
    root = bpy.data.objects.new(name, None)
    root.empty_display_size = 0.1
    col.objects.link(root)
    root.location = (HEAD_AXIS[0], HEAD_AXIS[1], 0.0)
    bpy.context.view_layer.update()
    inv = root.matrix_world.inverted()
    for o in col.objects:
        if o is not root and o.parent is None:
            o.parent = root
            o.matrix_parent_inverse = inv
    root.location = (HEAD_AXIS[0] + location[0], HEAD_AXIS[1] + location[1], location[2])
    return root


def orbit_position(angle_deg, radius, centre):
    a = math.radians(angle_deg)
    return Vector((centre[0] + radius * math.sin(a), centre[1] - radius * math.cos(a), centre[2]))


def eye_level_camera(name, lens, sensor=36.0, shift_y=0.0, clip=(0.05, 20000.0), collection=None):
    cd = bpy.data.cameras.new(name)
    cd.lens = lens
    cd.sensor_width = sensor
    cd.sensor_fit = 'HORIZONTAL'
    cd.shift_y = shift_y
    cd.clip_start, cd.clip_end = clip
    ob = bpy.data.objects.new(name, cd)
    (collection or bpy.context.scene.collection).objects.link(ob)
    return ob


def aim_level(cam, position, angle_deg):
    """Place the camera and aim it horizontally at the orbit axis (no pitch: framing is done with lens shift)."""
    cam.location = position
    cam.rotation_euler = (math.radians(90.0), 0.0, math.radians(angle_deg))


def animate_orbit(cam, radius, centre, n=N_FRAMES):
    """Camera on a level circle: a rig empty at the centre turns 360 deg over frames 1..n+1 (frame n+1 == frame 1)."""
    rig = bpy.data.objects.new(cam.name + ' rig', None)
    for c in cam.users_collection:
        c.objects.link(rig)
        break
    rig.location = centre
    cam.parent = rig
    cam.location = (0.0, -radius, 0.0)
    cam.rotation_euler = (math.radians(90.0), 0.0, 0.0)
    spin(rig, n)
    return rig


def spin(ob, n=N_FRAMES, sign=1.0):
    ob.rotation_mode = 'XYZ'
    for f, a in ((1, 0.0), (n + 1, sign * 2.0 * math.pi)):
        ob.rotation_euler = (0.0, 0.0, a)
        ob.keyframe_insert('rotation_euler', index=2, frame=f)
    act = ob.animation_data.action
    for fc in fcurves(act):
        for k in fc.keyframe_points:
            k.interpolation = 'LINEAR'
    ob.rotation_euler = (0.0, 0.0, 0.0)


def fcurves(action):
    """F-curves of an action in Blender 4.4+ (layered actions) or older."""
    if hasattr(action, 'fcurves') and not hasattr(action, 'layers'):
        return list(action.fcurves)
    out = []
    for layer in action.layers:
        for strip in layer.strips:
            for bag in strip.channelbags:
                out.extend(bag.fcurves)
    return out


def render_frames(scene, outdir, frames, prefix='f', skip_existing=True):
    """Resumable still-by-still render: one PNG per frame, existing files are kept."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    scene.render.image_settings.media_type = 'IMAGE'
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGB'
    scene.render.image_settings.compression = 30
    times = []
    for f in frames:
        path = outdir / f'{prefix}{f:04d}.png'
        if skip_existing and path.exists() and path.stat().st_size > 1000:
            continue
        t = time.time()
        scene.frame_set(f)
        scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        times.append(time.time() - t)
        log(f'frame {f}: {times[-1]:.1f} s -> {path.name}')
    return times
