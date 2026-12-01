"""Shared Blender scene for the Lyskamm renders: import the exported meshes, materials, backdrop, lights, camera.

Units: 1 Blender unit = 100 mm. The rocket parts hang under the empty `rocket`, which keeps the CAD frame
(nose tip at origin, axis -Z) in mm, so poses and props are given in CAD coordinates.
"""
import json
import math
import os

import bpy
from mathutils import Matrix, Vector

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
BUILD = os.path.join(REPO, 'renders', 'build')
MM = 0.01

# name -> (linear RGB, roughness, metallic, printed); airframe, fin and logo sampled from docs/images/lyskamm.jpg
LOOK = {
    'airframe': ((0.0030, 0.0037, 0.0060), 0.46, 0.0, True),  # ASA-CF, matte black
    'fin':      ((0.003, 0.082, 0.048), 0.50, 0.0, True),     # PETG-CF, green
    'logo':     ((0.200, 0.140, 0.075), 0.40, 0.55, True),    # PLA, bronze
    'accent':   ((0.85, 0.27, 0.015), 0.42, 0.0, True),
    'steel':    ((0.48, 0.48, 0.49), 0.34, 1.0, False),
    'alu':      ((0.78, 0.79, 0.81), 0.38, 1.0, False),
    'brass':    ((0.80, 0.56, 0.18), 0.28, 1.0, False),
    'carbon':   ((0.012, 0.012, 0.014), 0.22, 0.0, False),
    'pcb':      ((0.015, 0.22, 0.07), 0.35, 0.0, False),
    'battery':  ((0.04, 0.13, 0.45), 0.40, 0.2, False),
    'plastic':  ((0.012, 0.012, 0.012), 0.45, 0.0, False),
    'dark':     ((0.004, 0.004, 0.004), 0.60, 0.0, False),
}
# first matching substring wins
RULES = (('logo_', 'logo'), ('_fin_', 'fin'), ('carbon_rod', 'carbon'), ('brass', 'brass'), ('standoff', 'alu'),
         ('easymini', 'pcb'), ('lipo', 'battery'), ('strip', 'plastic'), ('switch', 'plastic'),
         ('terminal', 'pcb'), ('conductor_plug', 'accent'), ('seat_plug', 'accent'), ('hw_', 'steel'))
# 'lower_shell_switch' is a printed shell, not the switch
PRINTED_NAMES = ('lower_shell_switch',)


def material(key):
    name = 'ly_' + key
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    color, rough, metal, printed = LOOK[key]
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bsdf = nodes['Principled BSDF']
    bsdf.inputs['Base Color'].default_value = (*color, 1)
    bsdf.inputs['Roughness'].default_value = rough
    bsdf.inputs['Metallic'].default_value = metal
    if printed:
        bsdf.inputs['Specular IOR Level'].default_value = 0.3   # printed surfaces are satin, not glossy
        # faint 0.2 mm layer lines across the print direction (CAD Z) plus the grain of the filled filament
        coord = nodes.new('ShaderNodeTexCoord')
        split = nodes.new('ShaderNodeSeparateXYZ')
        wave = nodes.new('ShaderNodeMath')
        wave.operation = 'SINE'
        scale = nodes.new('ShaderNodeMath')
        scale.operation = 'MULTIPLY'
        scale.inputs[1].default_value = 2 * math.pi / 0.4   # object coords are in mm
        noise = nodes.new('ShaderNodeTexNoise')
        noise.inputs['Scale'].default_value = 3.0
        add = nodes.new('ShaderNodeMath')
        add.operation = 'MULTIPLY_ADD'
        add.inputs[1].default_value = 0.35
        bump = nodes.new('ShaderNodeBump')
        bump.inputs['Strength'].default_value = 0.25
        bump.inputs['Distance'].default_value = 0.08 * MM
        # shading-only rounded edges, so the joints between parts catch the light (no geometry change)
        edge = nodes.new('ShaderNodeBevel')
        edge.inputs['Radius'].default_value = 0.5 * MM
        links.new(edge.outputs['Normal'], bump.inputs['Normal'])
        links.new(coord.outputs['Object'], split.inputs[0])
        links.new(split.outputs['Z'], scale.inputs[0])
        links.new(scale.outputs[0], wave.inputs[0])
        links.new(coord.outputs['Object'], noise.inputs['Vector'])
        links.new(wave.outputs[0], add.inputs[0])
        links.new(noise.outputs['Fac'], add.inputs[2])
        links.new(add.outputs[0], bump.inputs['Height'])
        links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])
    return mat


def look_of(name):
    if name in PRINTED_NAMES:
        return 'airframe'
    for sub, key in RULES:
        if sub in name:
            return key
    return 'airframe'


def assign(obj, key):
    obj.data.materials.clear()
    obj.data.materials.append(material(key))


def manifest():
    with open(os.path.join(BUILD, 'manifest.json')) as f:
        return json.load(f)


def load():
    """Empty scene + all exported parts. Returns {name: object}; every object is a child of `rocket`."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    rocket = bpy.data.objects.new('rocket', None)
    bpy.context.scene.collection.objects.link(rocket)
    rocket.scale = (MM, MM, MM)
    objects = {}
    for part in manifest()['parts']:
        bpy.ops.wm.stl_import(filepath=os.path.join(BUILD, part['file']))
        obj = bpy.context.selected_objects[0]
        obj.name = part['name']
        bpy.ops.object.shade_smooth_by_angle(angle=math.radians(30))
        obj.parent = rocket
        assign(obj, look_of(part['name']))
        objects[part['name']] = obj
    return objects


def pose(nose_up_deg, roll_deg):
    """Nose toward +X, raised by nose_up_deg; roll 0 turns the logo toward the camera (-Y)."""
    rocket = bpy.data.objects['rocket']
    rot = Matrix.Rotation(math.radians(90 - nose_up_deg), 4, 'Y') @ \
        Matrix.Rotation(math.radians(180 + roll_deg), 4, 'Z')
    rocket.matrix_world = rot @ Matrix.Scale(MM, 4)
    bpy.context.view_layer.update()


def world_points(objects):
    bpy.context.view_layer.update()
    return [o.matrix_world @ v.co for o in objects for v in o.data.vertices]


def stage(objects, gap_mm=18, backdrop=(0.80, 0.81, 0.83)):
    """Seamless light-grey floor below the objects, soft key / fill / rim lights."""
    scene = bpy.context.scene
    pts = world_points(objects)
    low = min(p.z for p in pts) - gap_mm * MM
    centre = sum(pts, Vector()) / len(pts)
    bpy.ops.mesh.primitive_plane_add(size=2000, location=(0, 0, low))
    floor = bpy.context.object
    mat = bpy.data.materials.new('ly_floor')
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes['Principled BSDF']
    bsdf.inputs['Base Color'].default_value = (*backdrop, 1)
    bsdf.inputs['Roughness'].default_value = 0.9
    bsdf.inputs['Specular IOR Level'].default_value = 0.1
    floor.data.materials.append(mat)
    world = bpy.data.worlds.new('ly_world')
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes['Background']
    bg.inputs['Color'].default_value = (*backdrop, 1)
    bg.inputs['Strength'].default_value = 0.75
    for name, offset, size, power in (('key', (-3, -5, 7), 4.0, 700), ('fill', (7, -6, 2), 6.0, 220),
                                      ('rim', (1, 5, 3), 2.0, 500), ('strip', (0, -4, 4), 0.6, 150)):
        light = bpy.data.lights.new(name, 'AREA')
        light.energy = power
        light.size = size
        if name in ('strip', 'rim'):
            light.shape = 'RECTANGLE'
            light.size, light.size_y = 9.0, size
        obj = bpy.data.objects.new(name, light)
        obj.location = centre + Vector(offset)
        obj.rotation_euler = (-Vector(offset)).to_track_quat('-Z', 'Y').to_euler()
        scene.collection.objects.link(obj)


def camera(objects, azimuth_deg, elevation_deg, lens_mm, width, height, margin=1.08):
    """Camera looking from (azimuth, elevation) framing `objects`; azimuth 0 = from -Y."""
    scene = bpy.context.scene
    scene.render.resolution_x, scene.render.resolution_y = width, height
    cam = bpy.data.cameras.new('cam')
    cam.lens = lens_mm
    cam.clip_end = 5000
    obj = bpy.data.objects.new('cam', cam)
    scene.collection.objects.link(obj)
    scene.camera = obj
    az, el = math.radians(azimuth_deg), math.radians(elevation_deg)
    back = Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)))
    obj.rotation_euler = back.to_track_quat('Z', 'Y').to_euler()
    bpy.context.view_layer.update()
    coords = [c for p in world_points(objects) for c in p]
    loc, _ = obj.camera_fit_coords(bpy.context.evaluated_depsgraph_get(), coords)
    pts = world_points(objects)
    target = sum(pts, Vector()) / len(pts)
    depth = (loc - target).dot(back)
    obj.location = loc + back * depth * (margin - 1)
    return obj


def render(path, samples, scale=100):
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.render.resolution_percentage = scale
    scene.view_settings.view_transform = 'AgX'
    scene.view_settings.look = 'AgX - Medium High Contrast'
    scene.view_settings.exposure = 0.15
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGB'
    scene.render.image_settings.compression = 100
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
