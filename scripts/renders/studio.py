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

# name -> (linear RGB, roughness, metallic, printed); airframe, fin and logo sampled from docs/images/printed_rocket.jpg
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
    # inside views only
    'cut':      ((0.42, 0.40, 0.37), 0.60, 0.0, False),     # sectioned faces
    'petg':     ((0.62, 0.63, 0.65), 0.35, 0.0, False),
    'chute':    ((0.80, 0.07, 0.01), 0.65, 0.0, False),
    'kevlar':   ((0.75, 0.48, 0.04), 0.70, 0.0, False),
    'elastic':  ((0.70, 0.70, 0.68), 0.70, 0.0, False),
    'charge':   ((0.45, 0.01, 0.01), 0.45, 0.0, False),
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
    points = []
    for o in objects:
        # cords are curves: their bounding box is enough
        local = [v.co for v in o.data.vertices] if o.type == 'MESH' else [Vector(c) for c in o.bound_box]
        points += [o.matrix_world @ p for p in local]
    return points


def stage(objects, gap_mm=18, backdrop=(0.80, 0.81, 0.83)):
    """Seamless light-grey floor below the objects, soft key / fill / rim lights."""
    scene = bpy.context.scene
    pts = world_points(objects)
    low = min(p.z for p in pts) - gap_mm * MM
    centre = sum(pts, Vector()) / len(pts)
    # lamps follow the size of the subject (1 = the whole rocket), so every picture is exposed alike
    k = max((max(p[i] for p in pts) - min(p[i] for p in pts)) for i in range(3)) / 8.6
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
        light.energy = power * k * k
        light.size = size * k
        if name in ('strip', 'rim'):
            light.shape = 'RECTANGLE'
            light.size, light.size_y = 9.0 * k, size * k
        obj = bpy.data.objects.new(name, light)
        obj.location = centre + Vector(offset) * k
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


def ghost_material(color=(0.10, 0.13, 0.17), face=0.05, edge=0.75):
    """Glassy shell: almost clear where seen face-on, denser at grazing angles so the outline still reads."""
    mat = bpy.data.materials.new('ly_ghost')
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    nodes.remove(nodes['Principled BSDF'])
    clear = nodes.new('ShaderNodeBsdfTransparent')
    body = nodes.new('ShaderNodeBsdfPrincipled')
    body.inputs['Base Color'].default_value = (*color, 1)
    body.inputs['Roughness'].default_value = 0.25
    weight = nodes.new('ShaderNodeLayerWeight')
    weight.inputs['Blend'].default_value = 0.35
    ramp = nodes.new('ShaderNodeMapRange')
    ramp.inputs['To Min'].default_value = face
    ramp.inputs['To Max'].default_value = edge
    mix = nodes.new('ShaderNodeMixShader')
    links.new(weight.outputs['Facing'], ramp.inputs['Value'])
    links.new(ramp.outputs[0], mix.inputs['Fac'])
    links.new(clear.outputs[0], mix.inputs[1])
    links.new(body.outputs[0], mix.inputs[2])
    links.new(mix.outputs[0], nodes['Material Output'].inputs['Surface'])
    return mat


def cut(obj, lo, hi):
    """Remove the box lo..hi (CAD mm) from the object; the sectioned faces get the 'cut' look. Applied for good,
    so that framing and floor placement see the real shape."""
    mesh = bpy.data.meshes.new('cutter')
    corners = [(x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    mesh.from_pydata(corners, [], faces)
    mesh.materials.append(material('cut'))
    box = bpy.data.objects.new('cutter', mesh)
    bpy.context.scene.collection.objects.link(box)
    box.parent = bpy.data.objects['rocket']
    mod = obj.modifiers.new('cut', 'BOOLEAN')
    mod.object = box
    mod.operation = 'DIFFERENCE'
    mod.solver = 'EXACT'
    mod.material_mode = 'TRANSFER'
    bpy.context.view_layer.update()
    result = bpy.data.meshes.new_from_object(obj.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    obj.modifiers.clear()
    obj.data = result
    bpy.data.objects.remove(box)


def keep(objects, wanted):
    """Delete every loaded part whose name `wanted(name)` rejects; returns the remaining dict."""
    for name in [n for n in objects if not wanted(n)]:
        bpy.data.objects.remove(objects.pop(name))
    return objects


def finish(name, width, height):
    """Render docs/images/<name>.png, or a quick renders/build/preview/<name>.png with --preview."""
    import sys
    preview = '--preview' in sys.argv
    out = os.path.join(BUILD, 'preview', name + '.png') if preview \
        else os.path.join(REPO, 'docs', 'images', name + '.png')
    render(out, samples=32 if preview else 256, scale=60 if preview else 100)
    print('RENDERED', out)
