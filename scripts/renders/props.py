"""Render-only props: things the CAD does not model."""
import math

import bmesh
import bpy
from mathutils import Vector

import studio


def _mesh(name, bm, key):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    obj.parent = bpy.data.objects['rocket']
    studio.assign(obj, key)
    return obj


def cord(name, points, diameter, key):
    """A smooth cord through `points` (CAD mm)."""
    curve = bpy.data.curves.new(name, 'CURVE')
    curve.dimensions = '3D'
    curve.bevel_depth = diameter / 2
    curve.bevel_resolution = 4
    curve.use_fill_caps = True
    spline = curve.splines.new('BEZIER')
    spline.bezier_points.add(len(points) - 1)
    for point, co in zip(spline.bezier_points, points):
        point.co = co
        point.handle_left_type = point.handle_right_type = 'AUTO'
    curve.materials.append(studio.material(key))
    obj = bpy.data.objects.new(name, curve)
    bpy.context.scene.collection.objects.link(obj)
    obj.parent = bpy.data.objects['rocket']
    return obj


def packed_chute(z_low, z_high, radius):
    """A folded parachute: a soft pleated bundle on the rocket axis between two CAD heights."""
    bm = bmesh.new()
    rings, sectors = 90, 96
    rows = []
    for i in range(rings + 1):
        t = i / rings
        end = max(0.0, 1 - abs(2 * t - 1) ** 6) ** 0.5     # rounded ends
        row = []
        for j in range(sectors):
            a = 2 * math.pi * j / sectors
            folds = 1 + 0.10 * math.sin(9 * a + 5 * t) + 0.05 * math.sin(23 * t + 3 * a) - 0.12
            rr = max(0.3, radius * end * folds)
            row.append(bm.verts.new((rr * math.cos(a), rr * math.sin(a), z_low + t * (z_high - z_low))))
        rows.append(row)
    for low, high in zip(rows, rows[1:]):
        for j in range(sectors):
            k = (j + 1) % sectors
            bm.faces.new((low[j], low[k], high[k], high[j]))
    obj = _mesh('parachute', bm, 'chute')
    for poly in obj.data.polygons:
        poly.use_smooth = True
    return obj


def cylinder(name, centre, radius, length, key):
    """Plain cylinder along the rocket axis."""
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=32, radius1=radius, radius2=radius, depth=length)
    obj = _mesh(name, bm, key)
    obj.location = centre
    return obj


def screws(shank=0):
    """Countersunk M2 heads (Ø3.8, flush) with a hex socket in every radial clearance hole of the CAD.

    `shank` (mm) adds the threaded stem, for views where the screws are pulled out."""
    out = []
    for i, s in enumerate(studio.manifest()['screws']):
        d = Vector(s['dir'])
        turn = d.to_track_quat('Z', 'Y').to_matrix().to_4x4()
        for name, key, r_in, r_out, depth, top, segments in (
                ('screw', 'steel', 1.05, 1.85, 1.0, 0.05, 40), ('socket', 'dark', 0.75, 0.75, 0.3, 0.09, 6)):
            bm = bmesh.new()
            bmesh.ops.create_cone(bm, cap_ends=True, segments=segments, radius1=r_in, radius2=r_out, depth=depth)
            obj = _mesh('%s_%d' % (name, i), bm, key)
            matrix = turn.copy()
            matrix.translation = Vector(s['pos']) + d * (top - depth / 2)
            obj.matrix_local = matrix
            out.append(obj)
        if shank:
            bm = bmesh.new()
            bmesh.ops.create_cone(bm, cap_ends=True, segments=24, radius1=1.0, radius2=1.0, depth=shank)
            obj = _mesh('shank_%d' % i, bm, 'steel')
            matrix = turn.copy()
            matrix.translation = Vector(s['pos']) - d * (0.9 + shank / 2)
            obj.matrix_local = matrix
            out.append(obj)
    return out
