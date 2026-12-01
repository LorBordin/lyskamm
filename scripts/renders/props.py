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


def screws():
    """Countersunk M2 heads (Ø3.8, flush) with a hex socket in every radial clearance hole of the CAD."""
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
    return out
