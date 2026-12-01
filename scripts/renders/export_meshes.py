"""Export every part of lyskamm_asm (sub-assemblies included) as STL + manifest.json, for the renders.

Read-only on the CAD: run it on a COPY of the repo (parameters.FCStd, components/, assemblies/, same layout):
    LYSKAMM_ROOT=<copy> LYSKAMM_OUT=<repo>/renders/build ~/Applications/FreeCAD.AppImage freecadcmd \
        scripts/renders/export_meshes.py
Frame: nose tip at origin, rocket axis along -Z, mm.
"""
import json
import math
import os
import shutil
import traceback

import FreeCAD as App
import MeshPart
import Part

ROOT = os.environ['LYSKAMM_ROOT']
OUT = os.environ['LYSKAMM_OUT']

# outer parts whose radial M2 clearance holes receive a screw
SCREWED = ('nose_cone', 'mid_fuselage', 'lower_fuselage', 'parachute_seat', 'upper_shell', 'upper_shell_logo',
           'lower_shell_switch', 'lower_shell_ports')
# the logo inserts sit in the shell's own frame in the STEP import fuselage_w_logo_v2 (shell + inserts together)
LOGO_FILE = ('components', 'e-bay', 'fuselage_w_logo_v2.FCStd')
LOGO_MAX_VOL = 1000  # mm3: anything bigger in that file is the shell itself

def components(asm, plc, group):
    for o in asm.Group:
        if o.TypeId == 'App::Link':
            yield o, plc, group
        elif o.TypeId == 'Assembly::AssemblyLink':
            yield from components(o.LinkedObject, plc * o.Placement, o.Name)


def write(parts, name, group, shape):
    if shape.isNull() or not shape.Faces:
        raise RuntimeError('no shape for ' + name)
    file = name + '.stl'
    MeshPart.meshFromShape(Shape=shape, LinearDeflection=0.03, AngularDeflection=0.12).write(os.path.join(OUT, file))
    b = shape.BoundBox
    parts.append({'name': name, 'group': group, 'file': file,
                  'bbox': [b.XMin, b.YMin, b.ZMin, b.XMax, b.YMax, b.ZMax]})


def logo_inserts(doc):
    """The 7 insert solids, duplicates (stacked copies in the STEP) removed."""
    found = {}
    for o in doc.Objects:
        if o.TypeId == 'Part::Feature':
            for solid in o.Shape.Solids:
                if solid.Volume < LOGO_MAX_VOL:
                    c = solid.CenterOfMass
                    found[(round(c.x, 1), round(c.y, 1), round(c.z, 1))] = solid
    return [found[k] for k in sorted(found)]


def screw_holes(shape):
    """Outer end of every radial M2 clearance hole (the straight Ø2.1-2.2 cylinder under the countersink)."""
    found = {}
    for f in shape.Faces:
        s = f.Surface
        if not isinstance(s, Part.Cylinder) or abs(s.Axis.z) > 0.01 or not 1.04 <= s.Radius <= 1.11:
            continue
        c = f.CenterOfMass
        if not 28 <= math.hypot(c.x, c.y) <= 29:
            continue
        d = App.Vector(s.Axis.x, s.Axis.y, 0).normalize()
        if d.dot(App.Vector(c.x, c.y, 0)) < 0:
            d = -d
        key = (round(math.degrees(math.atan2(d.y, d.x))) % 360, round(s.Center.z, 1))
        found[key] = {'pos': [30 * d.x, 30 * d.y, s.Center.z], 'dir': [d.x, d.y, 0]}
    return list(found.values())


def main():
    shutil.rmtree(OUT, ignore_errors=True)
    os.makedirs(OUT)
    doc = App.openDocument(os.path.join(ROOT, 'assemblies', 'lyskamm_asm.FCStd'))
    logo = App.openDocument(os.path.join(ROOT, *LOGO_FILE))
    parts, screws, used = [], [], set()
    for o, plc, group in components(doc.getObject('Assembly'), App.Placement(), 'airframe'):
        shape = Part.getShape(o).copy()
        shape.Placement = plc.multiply(shape.Placement)
        name = o.Label if o.Label not in used else '%s_%s' % (group, o.Name)
        used.add(name)
        write(parts, name, group, shape)
        if name in SCREWED:
            screws += screw_holes(shape)
        if name == 'upper_shell_logo':
            for i, insert in enumerate(logo_inserts(logo), 1):
                s = insert.copy()
                s.Placement = plc.multiply(o.Placement).multiply(s.Placement)
                write(parts, 'logo_%d' % i, 'logo', s)
    with open(os.path.join(OUT, 'manifest.json'), 'w') as f:
        json.dump({'parts': parts, 'screws': screws}, f, indent=1)
    print('EXPORT done: %d parts, %d screws' % (len(parts), len(screws)))


try:
    main()
except Exception:
    traceback.print_exc()
    print('EXPORT FAILED')
