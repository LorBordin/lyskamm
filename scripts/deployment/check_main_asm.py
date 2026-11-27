"""Check assemblies/lyskamm_asm.FCStd (read-only). Run in the FreeCAD GUI.

Every joint valid with zero residual; interference of the e-bay sub-assembly with the other parts.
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

ebay = A.getObject("ebay")
inner = {o.Name: Part.getShape(o).transformed(ebay.Placement.toMatrix()) for o in ebay.Group
         if hasattr(o, "LinkedObject")}
others = {o.Name: Part.getShape(o) for o in asm.Group if o.TypeId == "App::Link"}
print("e-bay items:", len(inner), "| other parts:", len(others))
print("--- interference e-bay x rest (> 0.001 mm3)")
count = 0
for a, sa in inner.items():
    for b, sb in others.items():
        if sa.BoundBox.intersect(sb.BoundBox):
            common = sa.common(sb)
            if common.Volume > 0.001:
                bb = common.BoundBox
                count += 1
                print(f"  {a} x {b}: {common.Volume:.3f} mm3, station {-bb.ZMax:.2f}..{-bb.ZMin:.2f}")
print("  pairs:", count)
