"""Build the sunset neighborhood scene in Blender 4.3 or newer."""
import bpy
import math
import random
from mathutils import Vector
from pathlib import Path

ROOT = Path(__file__).resolve().parent
random.seed(22)
bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete(use_global=False)
for block in bpy.data.materials:
    bpy.data.materials.remove(block)

def material(name, color, roughness=0.85):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*color, 1)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get('Principled BSDF')
    bsdf.inputs['Base Color'].default_value = (*color, 1)
    bsdf.inputs['Roughness'].default_value = roughness
    return mat

soil = material('Sun-dried California grass', (0.43, .31, .17))
hills = material('Distant golden hills', (.40, .31, .24))
road_mat = material('Weathered asphalt', (.135, .14, .16))
line_mat = material('Road markings', (.72, .63, .43))
trunk_mat = material('Tree bark', (.16, .11, .085))
leaf_mats = [material('Olive foliage '+str(i), c) for i,c in enumerate([(.16,.23,.12),(.24,.29,.15),(.12,.20,.15),(.30,.31,.17)])]
wall_mats = [material('House stucco '+str(i),c) for i,c in enumerate([(.76,.66,.53),(.60,.62,.55),(.66,.58,.53),(.74,.72,.64),(.53,.60,.54)])]
roof_mats = [material('Terracotta tile '+str(i),c) for i,c in enumerate([(.39,.16,.10),(.48,.23,.14),(.30,.23,.21)])]
glass = material('Blue evening windows', (.10,.17,.22), .24)
trim = material('Window frames',(.71,.65,.55))
grass_mat = material('Golden grass blades',(.57,.41,.21))

def mesh(name, verts, faces, mat):
    data=bpy.data.meshes.new(name)
    data.from_pydata(verts,[],faces)
    data.update()
    obj=bpy.data.objects.new(name,data)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(mat)
    return obj

def box(name, loc, scale, mat):
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc)
    obj=bpy.context.object
    obj.name=name
    obj.dimensions=scale
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    obj.data.materials.append(mat)
    return obj

def height(x,y):
    return (1.6*math.sin(x*.055+y*.022)+1.3*math.cos(y*.065-x*.028)
            +.025*(y+25)+19*math.exp(-((y-116)/27)**2)*(1+.28*math.sin(x*.055))
            +5*math.exp(-((y-155)/30)**2))

verts=[]; faces=[]
NX,NY=130,160
for j in range(NY+1):
    y=-55+j*240/NY
    for i in range(NX+1):
        x=-145+i*290/NX
        verts.append((x,y,height(x,y)))
for j in range(NY):
    for i in range(NX):
        k=j*(NX+1)+i
        faces.append((k,k+1,k+NX+2,k+NX+1))
terrain=mesh('Rolling golden hills',verts,faces,soil)
for poly in terrain.data.polygons: poly.use_smooth=True

# Surface noise gives the hills variation without requiring external textures.
nodes=soil.node_tree.nodes; links=soil.node_tree.links
noise=nodes.new('ShaderNodeTexNoise'); noise.inputs['Scale'].default_value=1.8
ramp=nodes.new('ShaderNodeValToRGB')
ramp.color_ramp.elements[0].color=(.23,.17,.09,1)
ramp.color_ramp.elements[1].color=(.55,.43,.25,1)
links.new(noise.outputs['Fac'],ramp.inputs[0]); links.new(ramp.outputs['Color'],nodes.get('Principled BSDF').inputs['Base Color'])

def road_center(y): return 8*math.sin(y*.041)-4
rv=[]; rf=[]
for i in range(150):
    y=-48+i*155/149
    cx=road_center(y)
    for offset in [-3.5,3.5]:
        x=cx+offset; rv.append((x,y,height(x,y)+.075))
    if i:
        k=i*2; rf.append((k-2,k-1,k+1,k))
mesh('Winding neighborhood road',rv,rf,road_mat)
for y in range(-42,101,6):
    x=road_center(y)
    v=[(road_center(yy)+offset, yy,height(road_center(yy)+offset,yy)+.09) for yy,offset in [(y,-.055),(y,.055),(y+2,.055),(y+2,-.055)]]
    mesh('Faded center marking',v,[(0,1,2,3)],line_mat)

def house(x,y,index):
    z=height(x,y); w=random.uniform(3.5,5.3); d=random.uniform(3.8,5.7); h=random.uniform(2.4,3.5)
    walls=box('House %02d | stucco'%index,(x,y,z+h/2),(w,d,h),random.choice(wall_mats))
    roofmat=random.choice(roof_mats)
    e=.28; top=z+h; ridge=top+1.25
    v=[(x-w/2-e,y-d/2-e,top),(x+w/2+e,y-d/2-e,top),(x,y-d/2-e,ridge),
       (x-w/2-e,y+d/2+e,top),(x+w/2+e,y+d/2+e,top),(x,y+d/2+e,ridge)]
    mesh('House %02d | pitched tile roof'%index,v,[(0,3,5,2),(2,5,4,1),(0,2,1),(3,4,5)],roofmat)
    for off in [-w*.27,w*.27]:
        box('Window surround',(x+off,y-d/2-.035,z+h*.58),(.85,.09,.96),trim)
        box('Window glass',(x+off,y-d/2-.09,z+h*.58),(.69,.04,.8),glass)
    box('Front door',(x,y-d/2-.04,z+.85),(.65,.08,1.7),roofmat)
    if index%3==0: box('Chimney',(x+w*.25,y+d*.2,top+.65),(.55,.65,1.4),wall_mats[0])

idx=0
for row in range(7):
    y=7+row*12
    for side in [-1,1]:
        for col in range(1,5):
            x=road_center(y)+side*(8+col*9)+random.uniform(-2,2)
            house(x,y+random.uniform(-2,2),idx);idx+=1

# Reuse low-poly foliage meshes for a compact, editable environment.
for i in range(125):
    x=random.uniform(-74,74); y=random.uniform(-3,100)
    if abs(x-road_center(y))<6: continue
    z=height(x,y); size=random.uniform(1.6,3.3)
    bpy.ops.mesh.primitive_cone_add(vertices=7,radius1=.19,radius2=.11,depth=size,location=(x,y,z+size/2))
    trunk=bpy.context.object;trunk.name='Olive tree | trunk';trunk.data.materials.append(trunk_mat)
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2,radius=1,location=(x,y,z+size*1.1))
    crown=bpy.context.object;crown.name='Olive tree | wind canopy';crown.scale=(size*.75,size*.7,size*.72);crown.data.materials.append(random.choice(leaf_mats))
    for p in crown.data.polygons:p.use_smooth=True
    if i%4==0:
        phase=random.uniform(-.018,.018)
        for frame,angle in [(1,phase),(50,phase+.022),(100,phase-.018),(150,phase)]:
            crown.rotation_euler[1]=angle;crown.keyframe_insert('rotation_euler',frame=frame)

# Sparse clumps make the foreground feel like a dry hillside.
gv=[]; gf=[]
for _ in range(2300):
    x=random.uniform(-70,70);y=random.uniform(-38,105)
    if abs(x-road_center(y))<4.3:continue
    z=height(x,y)+.03
    for angle in [random.random()*6.28,random.random()*6.28]:
        length=random.uniform(.13,.48);width=.024; dx=math.cos(angle)*width;dy=math.sin(angle)*width
        k=len(gv);gv.extend([(x-dx,y-dy,z),(x+dx,y+dy,z),(x+.14,y+.06,z+length)])
        gf.append((k,k+1,k+2))
mesh('Dry meadow grasses',gv,gf,grass_mat)

world=bpy.data.worlds.new('Lavender sunset with drifting clouds');bpy.context.scene.world=world;world.use_nodes=True
n=world.node_tree.nodes;l=world.node_tree.links;n.clear()
out=n.new('ShaderNodeOutputWorld');bg=n.new('ShaderNodeBackground');bg.inputs['Strength'].default_value=.65
tex=n.new('ShaderNodeTexCoord');sep=n.new('ShaderNodeSeparateXYZ');l.new(tex.outputs['Normal'],sep.inputs[0])
grad=n.new('ShaderNodeMapRange');grad.inputs['From Min'].default_value=-.1;grad.inputs['From Max'].default_value=.9;l.new(sep.outputs['Z'],grad.inputs[0])
colors=n.new('ShaderNodeValToRGB');cr=colors.color_ramp
cr.elements.remove(cr.elements[1]);cr.elements[0].position=0;cr.elements[0].color=(.95,.34,.28,1)
for pos,col in [(.2,(.82,.29,.39,1)),(.5,(.42,.20,.43,1)),(1,(.15,.13,.30,1))]:cr.elements.new(pos).color=col
l.new(grad.outputs['Result'],colors.inputs[0])
mapnode=n.new('ShaderNodeVectorMath');mapnode.operation='MULTIPLY';mapnode.inputs[1].default_value=(3,3,10);l.new(tex.outputs['Normal'],mapnode.inputs[0])
cloud=n.new('ShaderNodeTexNoise');cloud.inputs['Scale'].default_value=3.2;cloud.inputs['Detail'].default_value=5;cloud.inputs['Roughness'].default_value=.7;l.new(mapnode.outputs['Vector'],cloud.inputs['Vector'])
cloudramp=n.new('ShaderNodeValToRGB');cloudramp.color_ramp.elements[0].position=.38;cloudramp.color_ramp.elements[0].color=(.04,.02,.07,1);cloudramp.color_ramp.elements[1].position=.68;cloudramp.color_ramp.elements[1].color=(.82,.56,.70,1);l.new(cloud.outputs['Fac'],cloudramp.inputs[0])
mix=n.new('ShaderNodeMixRGB');mix.blend_type='MULTIPLY';mix.inputs[0].default_value=.65;l.new(colors.outputs['Color'],mix.inputs[1]);l.new(cloudramp.outputs['Color'],mix.inputs[2]);l.new(mix.outputs[0],bg.inputs['Color']);l.new(bg.outputs[0],out.inputs[0])

# An inward-facing sky dome carries the photograph's sky into the GLB export.
bpy.ops.mesh.primitive_uv_sphere_add(segments=64,ring_count=32,radius=400,location=(0,30,0))
dome=bpy.context.object;dome.name='Lavender sunset sky dome'
bpy.ops.object.mode_set(mode='EDIT');bpy.ops.mesh.select_all(action='SELECT');bpy.ops.mesh.flip_normals();bpy.ops.object.mode_set(mode='OBJECT')
dome.visible_shadow=False;dome.visible_diffuse=False;dome.visible_glossy=False
for uv in dome.data.uv_layers.active.data:
    uv.uv.x *= 2.5
    uv.uv.y = (uv.uv.y - .5) * 3 + .15
sky=bpy.data.materials.new('Photographic lavender cloud sky');sky.use_nodes=True
sn=sky.node_tree.nodes;sl=sky.node_tree.links;sn.clear()
sout=sn.new('ShaderNodeOutputMaterial');em=sn.new('ShaderNodeEmission');em.inputs['Strength'].default_value=.9
image=sn.new('ShaderNodeTexImage');image.image=bpy.data.images.load(str(ROOT/'sunset-sky.jpg'));image.image.pack()
sl.new(image.outputs['Color'],em.inputs['Color']);sl.new(em.outputs[0],sout.inputs[0]);dome.data.materials.append(sky)
for poly in dome.data.polygons:poly.use_smooth=True

bpy.ops.object.light_add(type='SUN',location=(-40,-20,60));sun=bpy.context.object;sun.name='Warm evening sun';sun.rotation_euler=(math.radians(68),math.radians(-25),math.radians(-35));sun.data.energy=1.5;sun.data.color=(1,.66,.48);sun.data.angle=.15
bpy.ops.object.camera_add(location=(2,-35,14));camera=bpy.context.object;camera.name='Sunset overlook camera';target=Vector((0,58,15));camera.rotation_euler=(target-camera.location).to_track_quat('-Z','Y').to_euler();camera.data.lens=27
scene=bpy.context.scene;scene.camera=camera;scene.frame_end=150;scene.render.fps=30;scene.frame_set(1)
scene.render.engine='CYCLES';scene.cycles.samples=48;scene.cycles.use_denoising=False
scene.render.resolution_x=1440;scene.render.resolution_y=960;scene.render.resolution_percentage=100
scene.view_settings.view_transform='AgX'
scene.render.image_settings.file_format='PNG'
scene.render.filepath=str(ROOT/'sunset-preview.png')
for area in bpy.context.screen.areas:
    if area.type=='VIEW_3D':area.spaces.active.region_3d.view_perspective='CAMERA'
bpy.ops.wm.save_as_mainfile(filepath=str(ROOT/'sunset-environment.blend'))
bpy.ops.export_scene.gltf(filepath=str(ROOT/'sunset-environment.glb'),export_format='GLB',export_animations=True,export_cameras=True,export_lights=True)
bpy.ops.render.render(write_still=True)
