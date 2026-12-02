"""Shared conventions and helpers for the lavender-sunset environment build.

Every asset module in ``src/`` imports this file. It fixes the units, folders,
texture I/O, material construction and wind attributes so that the pieces fit
together and export cleanly to glTF for the Three.js site.

CONVENTIONS
-----------
* Units are metres. Blender is Z-up. The main camera stands at about (0, 0, 1.6)
  and looks toward +Y, so "front" of an asset faces -Y (toward the camera).
* Generated textures live in ``TEX_DIR`` (``sunset-environment/textures``) as
  8-bit PNG. Colour textures are sRGB, data textures (normal, masks) are
  Non-Color. Keep tiling textures at 1024 or 2048 px; never above 4096.
* Tiling textures are mapped by putting world-scale values straight into the UVs
  (UV = metres / tile size). Do not use Mapping nodes: the glTF exporter would
  need KHR_texture_transform for those.
* Materials must stay glTF-exportable: a single Principled BSDF fed by image
  textures, an optional vertex-colour multiply (Mix node, MULTIPLY, factor 1),
  an optional Normal Map node, and for cut-outs Alpha -> Math ROUND -> Alpha.
  ``pbr_material`` builds exactly that.
* Vegetation meshes carry four float POINT attributes describing wind motion.
  The scene assembler turns them into Blender wind and glTF morph targets:
    wind_bend      sway amplitude in metres at full wind (0 at the base).
    wind_phase     radians; constant per plant or per major branch.
    flutter_amp    leaf flutter amplitude in metres (0 on wood).
    flutter_phase  radians; random per leaf card.
* Vegetation mesh data has its origin at the trunk/stem base, Z up, real-world
  size, and stores its height in metres in ``mesh["height"]``.
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import bpy
import numpy as np

try:
    import OpenImageIO as oiio
except ImportError:  # pragma: no cover - Blender always bundles OIIO
    oiio = None

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / 'src'
TEX_DIR = ROOT / 'textures'
BLENDER = '/Volumes/Blender/Blender.app/Contents/MacOS/Blender'

WIND_ATTRS = ('wind_bend', 'wind_phase', 'flutter_amp', 'flutter_phase')

# The main view direction and the light that matters at dusk.
CAMERA_LOCATION = (0.0, 0.0, 1.6)
VIEW_DIRECTION = (0.0, 1.0, 0.0)
WIND_DIRECTION = (0.82, 0.57, 0.0)  # prevailing breeze, blowing toward +X/+Y

# Triangle budgets per asset instance, by level of detail.
LOD_BUDGET = {
    'tree': {'near': 9000, 'mid': 1800, 'far': 200, 'xfar': 64},
    'shrub': {'near': 2500, 'mid': 600, 'far': 60, 'xfar': 30},
    'house': {'near': 9000, 'mid': 2500, 'far': 400},
    'ground_cover_clump': {'near': 400},
}


# --------------------------------------------------------------------------- images
def tex_path(name: str) -> Path:
    TEX_DIR.mkdir(parents=True, exist_ok=True)
    return TEX_DIR / name


def save_image(name: str, array: np.ndarray) -> Path:
    """Write an image to ``TEX_DIR/name`` as 8-bit PNG.

    ``array`` is float in 0..1 with shape (H, W), (H, W, 3) or (H, W, 4).
    Row 0 is the TOP of the image (normal image convention, not Blender's).
    Values are written as-is: give display-referred sRGB values for colour
    textures and raw data for normal maps and masks.
    """
    arr = np.asarray(array, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    h, w, c = arr.shape
    path = tex_path(name)
    # write to a private temp file and rename, so concurrent readers never see a partial PNG
    tmp = path.with_name(f'.{path.stem}.{os.getpid()}.tmp.png')
    out = oiio.ImageOutput.create(str(tmp))
    spec = oiio.ImageSpec(w, h, c, oiio.UINT8)
    out.open(str(tmp), spec)
    out.write_image(np.ascontiguousarray((np.clip(arr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)))
    out.close()
    os.replace(tmp, path)
    return path


def read_image(path: str | Path) -> np.ndarray:
    """Read any image to float32 (H, W, C), row 0 = top."""
    buf = oiio.ImageBuf(str(path))
    return np.asarray(buf.get_pixels(oiio.FLOAT), dtype=np.float32)


def load_image(name: str, colorspace: str = 'sRGB') -> bpy.types.Image:
    """Load (or reuse) a texture from ``TEX_DIR`` as a Blender image."""
    path = tex_path(name)
    for img in bpy.data.images:
        if img.filepath and Path(bpy.path.abspath(img.filepath)).resolve() == path.resolve():
            img.colorspace_settings.name = colorspace
            return img
    img = bpy.data.images.load(str(path))
    img.name = name
    img.colorspace_settings.name = colorspace
    return img


def srgb_to_linear(c):
    c = np.asarray(c, dtype=np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    c = np.clip(np.asarray(c, dtype=np.float64), 0, None)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


# ---------------------------------------------------------------- numpy noise kit
def fbm_tileable(shape, octaves=6, base_freq=4, persistence=0.5, seed=0):
    """Seamlessly tiling fractal value noise in 0..1, shape (H, W)."""
    rng = np.random.default_rng(seed)
    h, w = shape
    out = np.zeros(shape, np.float64)
    amp, total = 1.0, 0.0
    for o in range(octaves):
        f = base_freq * 2 ** o
        fy, fx = max(1, int(round(f * h / max(h, w)))), max(1, int(round(f * w / max(h, w))))
        grid = rng.random((fy, fx))
        out += amp * _bicubic_wrap(grid, h, w)
        total += amp
        amp *= persistence
    return out / total


def _bicubic_wrap(grid, h, w):
    gy, gx = grid.shape
    ys = np.arange(h) * gy / h
    xs = np.arange(w) * gx / w
    y0 = np.floor(ys).astype(int); x0 = np.floor(xs).astype(int)
    ty = ys - y0; tx = xs - x0
    sy = ty * ty * (3 - 2 * ty); sx = tx * tx * (3 - 2 * tx)
    a = grid[np.ix_(y0 % gy, x0 % gx)]
    b = grid[np.ix_(y0 % gy, (x0 + 1) % gx)]
    c = grid[np.ix_((y0 + 1) % gy, x0 % gx)]
    d = grid[np.ix_((y0 + 1) % gy, (x0 + 1) % gx)]
    top = a + (b - a) * sx[None, :]
    bot = c + (d - c) * sx[None, :]
    return top + (bot - top) * sy[:, None]


def gaussian_blur_wrap(img, sigma):
    """Periodic Gaussian blur via FFT; works on (H, W) or (H, W, C)."""
    if sigma <= 0:
        return img
    h, w = img.shape[:2]
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    kernel = np.exp(-2 * (math.pi ** 2) * (sigma ** 2) * (fx ** 2 + fy ** 2))
    if img.ndim == 2:
        return np.real(np.fft.ifft2(np.fft.fft2(img) * kernel))
    return np.stack([np.real(np.fft.ifft2(np.fft.fft2(img[..., i]) * kernel)) for i in range(img.shape[2])], -1)


def height_to_normal(height, strength=1.0):
    """Tangent-space normal map (0..1 encoded, OpenGL/glTF +Y up) from a tiling height field."""
    dx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) * 0.5 * strength
    dy = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) * 0.5 * strength
    # row 0 is the top of the image, so +V (glTF/Blender +Y) points to decreasing rows
    n = np.stack([-dx, dy, np.ones_like(height)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return n * 0.5 + 0.5


# ------------------------------------------------------------------ materials
def set_specular_level(mat, level: float):
    """Principled 'Specular IOR Level' (0.5 = default F0 0.04, 0 = no specular). Exports as
    KHR_materials_specular (specularFactor = 2 x level), which three.js reads, so Cycles and
    the web agree. Used on rough natural ground seen at grazing angles, where a planar
    Fresnel sheen of the bright sky would wash out the albedo."""
    for n in mat.node_tree.nodes:
        if n.type == 'BSDF_PRINCIPLED':
            n.inputs['Specular IOR Level'].default_value = level
    return mat


def pbr_material(name: str, *, base_color=(0.5, 0.5, 0.5), base_color_tex: str | None = None,
                 vertex_color: str | None = None, alpha_clip: bool = False,
                 normal_tex: str | None = None, normal_strength: float = 1.0,
                 roughness: float = 0.85, metallic: float = 0.0, specular: float = 0.5,
                 double_sided: bool = False, uv_map: str | None = None,
                 emission_color=None, emission_strength: float = 0.0) -> bpy.types.Material:
    """Create a glTF-exportable Principled material.

    base_color is linear RGB, used when there is no texture (or as a tint when
    there is one, via the vertex colour slot only). ``vertex_color`` names a
    colour attribute multiplied into the base colour. ``alpha_clip`` uses the
    texture alpha with a 0.5 cut-off (glTF MASK).
    """
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial'); out.location = (500, 0)
    bsdf = nt.nodes.new('ShaderNodeBsdfPrincipled'); bsdf.location = (200, 0)
    nt.links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])
    bsdf.inputs['Roughness'].default_value = roughness
    bsdf.inputs['Metallic'].default_value = metallic
    bsdf.inputs['IOR'].default_value = 1.0 + 1.0 * specular  # 0.5 -> 1.5
    uv = None
    if uv_map:
        uv = nt.nodes.new('ShaderNodeUVMap'); uv.uv_map = uv_map; uv.location = (-900, 0)
    color_socket = None
    if base_color_tex:
        tex = nt.nodes.new('ShaderNodeTexImage'); tex.location = (-600, 150)
        tex.image = load_image(base_color_tex, 'sRGB')
        tex.interpolation = 'Linear'
        if uv:
            nt.links.new(uv.outputs['UV'], tex.inputs['Vector'])
        color_socket = tex.outputs['Color']
        if alpha_clip:
            rnd = nt.nodes.new('ShaderNodeMath'); rnd.operation = 'ROUND'; rnd.location = (-150, -150)
            nt.links.new(tex.outputs['Alpha'], rnd.inputs[0])
            nt.links.new(rnd.outputs[0], bsdf.inputs['Alpha'])
    else:
        bsdf.inputs['Base Color'].default_value = (*base_color, 1.0)
    if vertex_color:
        vc = nt.nodes.new('ShaderNodeVertexColor'); vc.layer_name = vertex_color; vc.location = (-600, -100)
        if color_socket is None:
            # constant colour x vertex colour (exports as baseColorFactor x COLOR_0)
            mix = nt.nodes.new('ShaderNodeMix'); mix.location = (-250, 100)
            mix.data_type = 'RGBA'; mix.blend_type = 'MULTIPLY'
            mix.inputs['Factor'].default_value = 1.0
            mix.inputs['A'].default_value = (*base_color, 1.0)
            nt.links.new(vc.outputs['Color'], mix.inputs['B'])
            color_socket = mix.outputs['Result']
        else:
            mix = nt.nodes.new('ShaderNodeMix'); mix.location = (-250, 100)
            mix.data_type = 'RGBA'; mix.blend_type = 'MULTIPLY'
            mix.inputs['Factor'].default_value = 1.0
            nt.links.new(color_socket, mix.inputs['A'])
            nt.links.new(vc.outputs['Color'], mix.inputs['B'])
            color_socket = mix.outputs['Result']
    if color_socket is not None:
        nt.links.new(color_socket, bsdf.inputs['Base Color'])
    if normal_tex:
        ntex = nt.nodes.new('ShaderNodeTexImage'); ntex.location = (-600, -350)
        ntex.image = load_image(normal_tex, 'Non-Color')
        if uv:
            nt.links.new(uv.outputs['UV'], ntex.inputs['Vector'])
        nmap = nt.nodes.new('ShaderNodeNormalMap'); nmap.location = (-250, -350)
        nmap.inputs['Strength'].default_value = normal_strength
        if uv_map:
            nmap.uv_map = uv_map
        nt.links.new(ntex.outputs['Color'], nmap.inputs['Color'])
        nt.links.new(nmap.outputs['Normal'], bsdf.inputs['Normal'])
    if emission_color is not None and emission_strength > 0:
        bsdf.inputs['Emission Color'].default_value = (*emission_color, 1.0)
        bsdf.inputs['Emission Strength'].default_value = emission_strength
    mat.use_backface_culling = not double_sided
    mat.surface_render_method = 'DITHERED'
    if alpha_clip:
        mat.use_transparency_overlap = False
    return mat


def unlit_material(name: str, tex_name: str) -> bpy.types.Material:
    """Image colour straight into the output: exported as KHR_materials_unlit."""
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree; nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial'); out.location = (300, 0)
    tex = nt.nodes.new('ShaderNodeTexImage'); tex.image = load_image(tex_name, 'sRGB')
    nt.links.new(tex.outputs['Color'], out.inputs['Surface'])
    mat.use_backface_culling = False
    return mat


# --------------------------------------------------------------------- meshes
def collection(name: str, parent: bpy.types.Collection | None = None) -> bpy.types.Collection:
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
        (parent or bpy.context.scene.collection).children.link(col)
    return col


def mesh_from_arrays(name: str, verts, faces, *, uvs=None, material_indices=None,
                     materials=(), smooth=True) -> bpy.types.Mesh:
    """Build mesh data quickly.

    verts: (N, 3) array; faces: list of index tuples (tris/quads/ngons);
    uvs: optional (L, 2) array, one UV per face corner in face order
    (or a dict {uv_name: (L, 2)} for several UV maps);
    material_indices: optional per-face ints into ``materials``.
    """
    verts = np.asarray(verts, dtype=np.float32)
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(verts))
    me.vertices.foreach_set('co', verts.ravel())
    sizes = np.array([len(f) for f in faces], dtype=np.int32)
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int32)
    flat = np.fromiter((i for f in faces for i in f), dtype=np.int32, count=int(sizes.sum()))
    me.loops.add(len(flat))
    me.loops.foreach_set('vertex_index', flat)
    me.polygons.add(len(faces))
    me.polygons.foreach_set('loop_start', starts)
    me.polygons.foreach_set('loop_total', sizes)
    if uvs is not None:
        maps = uvs if isinstance(uvs, dict) else {'UVMap': uvs}
        for uv_name, arr in maps.items():
            layer = me.uv_layers.new(name=uv_name)
            layer.data.foreach_set('uv', np.asarray(arr, dtype=np.float32).ravel())
    for m in materials:
        me.materials.append(m)
    if material_indices is not None:
        me.polygons.foreach_set('material_index', np.asarray(material_indices, dtype=np.int32))
    me.update(calc_edges=True)
    me.validate(clean_customdata=False)
    me.polygons.foreach_set('use_smooth', np.full(len(faces), bool(smooth)))
    return me


def set_point_attribute(me: bpy.types.Mesh, name: str, values, kind: str = 'FLOAT') -> None:
    attr = me.attributes.get(name) or me.attributes.new(name, kind, 'POINT')
    key = 'value' if kind == 'FLOAT' else 'vector' if kind == 'FLOAT_VECTOR' else 'color'
    attr.data.foreach_set(key, np.asarray(values, dtype=np.float32).ravel())


def set_wind(me: bpy.types.Mesh, bend, phase, flutter_amp=None, flutter_phase=None) -> None:
    """Attach the four wind attributes (one value per vertex)."""
    n = len(me.vertices)
    set_point_attribute(me, 'wind_bend', np.broadcast_to(np.asarray(bend, np.float32), (n,)))
    set_point_attribute(me, 'wind_phase', np.broadcast_to(np.asarray(phase, np.float32), (n,)))
    set_point_attribute(me, 'flutter_amp', np.zeros(n) if flutter_amp is None else np.broadcast_to(flutter_amp, (n,)))
    set_point_attribute(me, 'flutter_phase', np.zeros(n) if flutter_phase is None else np.broadcast_to(flutter_phase, (n,)))


def object_from_mesh(name: str, me: bpy.types.Mesh, col: bpy.types.Collection | None = None,
                     location=(0, 0, 0), rotation_z: float = 0.0, scale: float = 1.0) -> bpy.types.Object:
    obj = bpy.data.objects.new(name, me)
    (col or bpy.context.scene.collection).objects.link(obj)
    obj.location = location
    obj.rotation_euler = (0, 0, rotation_z)
    obj.scale = (scale, scale, scale)
    return obj


def triangle_count(obj_or_mesh) -> int:
    me = obj_or_mesh.data if isinstance(obj_or_mesh, bpy.types.Object) else obj_or_mesh
    return sum(len(p.vertices) - 2 for p in me.polygons)


# ----------------------------------------------------------------- rendering
def enable_gpu() -> str:
    prefs = bpy.context.preferences.addons['cycles'].preferences
    try:
        prefs.compute_device_type = 'METAL'
        prefs.get_devices()
        for d in prefs.devices:
            d.use = d.type == 'METAL'
        bpy.context.scene.cycles.device = 'GPU'
        return 'GPU'
    except Exception:
        bpy.context.scene.cycles.device = 'CPU'
        return 'CPU'


def color_management(scene=None) -> None:
    """Locked display transform: plain sRGB ('Standard'), which matches three.js
    NoToneMapping + SRGBColorSpace output. (The dusk scene lives in the dark range
    where Khronos PBR Neutral's toe strips green, so no tone curve is used.)"""
    scene = scene or bpy.context.scene
    scene.view_settings.view_transform = 'Standard'
    scene.view_settings.look = 'None'
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0
    scene.display_settings.display_device = 'sRGB'


def preview_sky_equirect(width=1024, height=512) -> np.ndarray:
    """Approximate dusk sky (display sRGB values) used for isolated asset previews.

    Lavender zenith, coral-pink band near the horizon, dark warm ground. The
    final scene replaces this with the real sky panorama.
    """
    v = (np.arange(height) + 0.5) / height          # 0 top .. 1 bottom
    elev = (0.5 - v) * math.pi                       # +pi/2 zenith .. -pi/2 nadir
    e = np.clip(elev / (math.pi / 2), -1, 1)[:, None]
    zen = np.array([0.66, 0.50, 0.72]); hor = np.array([0.93, 0.60, 0.66]); gnd = np.array([0.22, 0.18, 0.17])
    t = np.clip(e, 0, 1) ** 0.45
    sky = hor * (1 - t[..., None]) + zen * t[..., None]
    sky = np.where(e[..., None] >= 0, sky, gnd)
    return np.broadcast_to(sky, (height, width, 3)).astype(np.float32)


def setup_preview_world(strength: float = 1.0) -> None:
    """World lit by the approximate dusk sky (no sun: the sun has set).

    The sky image is built in memory (no file), so parallel Blender processes
    never race on a shared PNG.
    """
    sky = preview_sky_equirect()
    h, w, _ = sky.shape
    img = bpy.data.images.get('_preview_sky') or bpy.data.images.new('_preview_sky', w, h, alpha=False, float_buffer=True)
    img.colorspace_settings.name = 'Linear Rec.709'
    rgba = np.ones((h, w, 4), np.float32)
    rgba[..., :3] = srgb_to_linear(sky[::-1])  # Blender pixel rows start at the bottom
    img.pixels.foreach_set(rgba.ravel())
    # persist through save/reload: write a private EXR, pack it, delete the file
    import tempfile
    tmp = Path(tempfile.gettempdir()) / f'_preview_sky_{os.getpid()}.exr'
    img.filepath_raw = str(tmp)
    img.file_format = 'OPEN_EXR'
    img.save()
    img.pack()
    try:
        tmp.unlink()
    except OSError:
        pass
    world = bpy.data.worlds.get('Preview dusk') or bpy.data.worlds.new('Preview dusk')
    bpy.context.scene.world = world
    world.use_nodes = True
    nt = world.node_tree; nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputWorld')
    bg = nt.nodes.new('ShaderNodeBackground'); bg.inputs['Strength'].default_value = strength
    env = nt.nodes.new('ShaderNodeTexEnvironment'); env.image = img
    nt.links.new(env.outputs['Color'], bg.inputs['Color'])
    nt.links.new(bg.outputs['Background'], out.inputs['Surface'])


def render_preview(path: str | Path, *, camera_location, target, lens=50.0, resolution=(960, 540),
                   samples=64, engine='CYCLES', film_transparent=False) -> Path:
    """Render the current scene from a temporary camera to ``path`` (PNG)."""
    from mathutils import Vector
    scene = bpy.context.scene
    cam_data = bpy.data.cameras.new('_preview_cam'); cam_data.lens = lens; cam_data.clip_end = 20000
    cam = bpy.data.objects.new('_preview_cam', cam_data); scene.collection.objects.link(cam)
    cam.location = camera_location
    cam.rotation_euler = (Vector(target) - Vector(camera_location)).to_track_quat('-Z', 'Y').to_euler()
    prev_cam = scene.camera; scene.camera = cam
    scene.render.engine = engine
    if engine == 'CYCLES':
        enable_gpu()
        scene.cycles.samples = samples
        scene.cycles.use_denoising = True
        scene.cycles.max_bounces = 6
        scene.cycles.transparent_max_bounces = 24
    scene.render.resolution_x, scene.render.resolution_y = resolution
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = film_transparent
    color_management(scene)
    scene.render.image_settings.file_format = 'PNG'
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    scene.camera = prev_cam
    bpy.data.objects.remove(cam); bpy.data.cameras.remove(cam_data)
    return Path(path)


def reset_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    color_management()
