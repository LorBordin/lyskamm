"""Check assemblies/lyskamm_asm.FCStd (read-only). Run in the FreeCAD GUI.

Every joint valid with zero residual; interference of the sub-assemblies (e-bay, parachute bay) with the
other parts and with each other.
"""
import math

import FreeCAD as App
import Part
import UtilsAssembly

PATH = "/home/lorenzo/projects/lyskamm/assemblies/lyskamm_asm.FCStd"
A = App.listDocuments().get("lyskamm_asm") or App.openDocument(PATH)
asm = A.getObject("Assembly")

joints = [o for o in A.getObject("Joints").Group if hasattr(o, "Reference1")]
bad = []
for j in joints:
    a = UtilsAssembly.getJcsGlobalPlc(j.Placement1, j.Reference1)
    b = UtilsAssembly.getJcsGlobalPlc(j.Placement2, j.Reference2)
    dp = (a.Base - b.Base).Length
    axis = a.Rotation.multVec(App.Vector(0, 0, 1)).getAngle(b.Rotation.multVec(App.Vector(0, 0, 1)))
    axis = min(axis, math.pi - axis)
    broken = j.State != ["Up-to-date"] or any("?" in s for r in (j.Reference1, j.Reference2) for s in r[1])
    if broken or dp > 1e-4 or axis > 1e-5:
        bad.append((j.Name, j.State, round(dp, 5), round(axis, 6)))
print("joints:", len(joints), "| bad:", bad or "none")

subs = [o for o in asm.Group if o.TypeId == "Assembly::AssemblyLink"]
inner = {}
for sub in subs:
    for o in sub.Group:
        if hasattr(o, "LinkedObject"):
            inner[sub.Name + "/" + o.Name] = Part.getShape(o).transformed(sub.Placement.toMatrix())
others = {o.Name: Part.getShape(o) for o in asm.Group if o.TypeId == "App::Link"}
print("sub-assemblies:", [s.Name for s in subs], "| items:", len(inner), "| other parts:", len(others))
print("--- interference sub-assembly items x rest and x other sub-assemblies (> 0.001 mm3)")
count = 0
pairs = [(a, sa, b, sb) for a, sa in inner.items() for b, sb in others.items()]
names = list(inner)
pairs += [(a, inner[a], b, inner[b]) for i, a in enumerate(names) for b in names[i + 1:]
          if a.split("/")[0] != b.split("/")[0]]
for a, sa, b, sb in pairs:
    if sa.BoundBox.intersect(sb.BoundBox):
        common = sa.common(sb)
        if common.Volume > 0.001:
            bb = common.BoundBox
            count += 1
            print(f"  {a} x {b}: {common.Volume:.3f} mm3, station {-bb.ZMax:.2f}..{-bb.ZMin:.2f}")
print("  pairs:", count)
