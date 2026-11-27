"""One-off (2026-11-27): replace the old e-bay links of lyskamm_asm by the e-bay sub-assembly.

Run in the FreeCAD GUI on a freshly opened, unmodified lyskamm_asm. Does NOT save.
"""
import FreeCAD as App
import JointObject
import Part
import UtilsAssembly

ROOT = "/home/lorenzo/projects/lyskamm"
OLD = ["upper_closure", "ebay_upper_a", "ebay_upper_b", "mid_closure", "ebay_lower_a", "ebay_lower_logo",
       "lower_closure", "alu_rod_upper_1", "alu_rod_upper_2", "alu_rod_lower_1", "alu_rod_lower_2"]

A = App.getDocument("lyskamm_asm")
asm = A.getObject("Assembly")
jg = A.getObject("Joints")
sub_doc = App.listDocuments().get("ebay_asm") or App.openDocument(ROOT + "/assemblies/ebay_asm.FCStd")

before = {o.Name: App.Placement(o.Placement) for o in asm.Group if o.TypeId == "App::Link" and o.Name not in OLD}
nose_edge = A.getObject("Fixed_upper_closure").Reference1[1][0]
nose_side_edge = A.getObject("Fixed_upper_closure").Reference2[1][0]      # on upper_closure, still valid
seat_edge = A.getObject("Fixed_parachute_seat").Reference2[1][0]          # on the seat, still valid

for joint in [o for o in jg.Group if hasattr(o, "Reference1")]:
    if any(r and r[0] and r[0].Name in OLD for r in (joint.Reference1, joint.Reference2)):
        A.removeObject(joint.Name)
for name in OLD:
    A.removeObject(name)

ebay = asm.newObject("Assembly::AssemblyLink", "ebay")
ebay.LinkedObject = sub_doc.getObject("ebay")
ebay.Label = "ebay"
ebay.recompute()
ebay.Rigid = True
ebay.Placement = App.Placement()
A.recompute()
children = {o.LinkedObject.Document.Name + "/" + o.Name: o for o in ebay.Group if hasattr(o, "LinkedObject")}


def child(source_doc):
    """The inner link of `ebay` showing the part from document `source_doc`."""
    for o in ebay.Group:
        if hasattr(o, "LinkedObject") and o.getLinkedObject(True).Document.Name == source_doc:
            return o
    raise KeyError(source_doc)


def ref(moving, prefix, edge):
    return [moving, [prefix + edge, prefix + edge]]


def nearest_circle(obj, target_world):
    """Largest circle of the part whose centre is nearest to target_world."""
    shape = obj.getLinkedObject(True).Shape
    local = (ebay.Placement * obj.Placement).inverse().multVec(target_world)
    found = [(round((e.Curve.Center - local).Length, 4), -e.Curve.Radius, "Edge%d" % (i + 1))
             for i, e in enumerate(shape.Edges) if isinstance(e.Curve, Part.Circle)]
    return min(found)[2]


def fixed(name, label, ref1, ref2):
    """Fixed joint that keeps the current placements (offset on side 2)."""
    joint = jg.newObject("App::FeaturePython", name)
    JointObject.Joint(joint, 0)
    JointObject.ViewProviderJoint(joint.ViewObject)
    jcs1 = UtilsAssembly.findPlacement(ref1, False)
    jcs2 = UtilsAssembly.findPlacement(ref2, False)
    world1 = UtilsAssembly.getGlobalPlacement(ref1) * jcs1
    joint.Offset2 = jcs2.inverse() * UtilsAssembly.getGlobalPlacement(ref2).inverse() * world1
    joint.Reference1 = ref1
    joint.Reference2 = ref2
    joint.Placement1 = jcs1
    joint.Placement2 = jcs2 * joint.Offset2
    joint.Label = label
    return joint


nose = A.getObject("nose_cone")
seat = A.getObject("parachute_seat")
upper = child("upper_closure")
lower = child("lower_closure_v2")

fixed("Fixed_ebay", "Fixed_ebay_to_nose_cone",
      [nose, [nose_edge, nose_edge]], ref(ebay, upper.Name + ".", nose_side_edge))
seat_ref = [seat, [seat_edge, seat_edge]]
seat_point = (UtilsAssembly.getGlobalPlacement(seat_ref) * UtilsAssembly.findPlacement(seat_ref, False)).Base
lower_edge = nearest_circle(lower, App.Vector(0, 0, seat_point.z))
fixed("Fixed_parachute_seat", "Fixed_parachute_seat_to_ebay", ref(ebay, lower.Name + ".", lower_edge), seat_ref)

A.recompute()
result = asm.solve()
A.recompute()

print("ebay children:", len(ebay.Group), "| inner names:", upper.Name, lower.Name, "| seat joint edge", lower_edge,
      "at station", -seat_point.z)
print("solve", result, "| ebay moved", ebay.Placement.Base, ebay.Placement.Rotation.Angle)
moved = [n for n, p in before.items()
         if (A.getObject(n).Placement.Base - p.Base).Length > 1e-6
         or abs((A.getObject(n).Placement.Rotation * p.Rotation.inverted()).Angle) % 6.283185307 > 1e-6]
print("parts moved:", moved or "none")
