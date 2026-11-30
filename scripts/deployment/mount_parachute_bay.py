"""One-off (2026-11-30): replace the seat and low_chute_ret links of lyskamm_asm by the parachute-bay sub-assembly.

Run in the FreeCAD GUI on a freshly opened, unmodified lyskamm_asm. Does NOT save.
Joints are re-made on the largest circle nearest to the joint point, with offsets that keep the saved placements.
"""
import FreeCAD as App
import JointObject
import Part
import UtilsAssembly

ROOT = "/home/lorenzo/projects/lyskamm"
OLD = ["parachute_seat", "low_chute_ret"]
V = App.Vector

A = App.getDocument("lyskamm_asm")
asm = A.getObject("Assembly")
jg = A.getObject("Joints")
sub_doc = App.listDocuments().get("parachute_bay_asm") or App.openDocument(ROOT + "/assemblies/parachute_bay_asm.FCStd")

before = {o.Name: App.Placement(o.Placement) for o in asm.Group
          if o.TypeId in ("App::Link", "Assembly::AssemblyLink") and o.Name not in OLD}
mid_edge = A.getObject("Fixed_mid_fuselage").Reference2[1][0]               # on mid_fuselage, still valid
rod_edges = {i: A.getObject(f"Fixed_carbon_rod_{i}").Reference2[1][0] for i in range(1, 5)}

removed = []
for joint in [o for o in jg.Group if hasattr(o, "Reference1")]:
    if any(r and r[0] and r[0].Name in OLD for r in (joint.Reference1, joint.Reference2)):
        removed.append(joint.Name)
        A.removeObject(joint.Name)
for name in OLD:
    A.removeObject(name)

bay = asm.newObject("Assembly::AssemblyLink", "parachute_bay")
bay.LinkedObject = sub_doc.getObject("parachute_bay")
bay.Label = "parachute_bay"
bay.recompute()
bay.Rigid = True
bay.Placement = App.Placement()
A.recompute()

ebay = A.getObject("ebay")


def child(sub, link_name):
    for o in sub.Group:
        if getattr(o, "Name", "") == link_name or getattr(o, "Label", "") == link_name:
            return o
    raise KeyError(link_name)


def ref(moving, prefix, edge):
    return [moving, [prefix + edge, prefix + edge]]


def nearest_circle(sub, obj, target_world):
    """Largest circle of the part whose centre is nearest to target_world (sub = None for a top-level link)."""
    shape = obj.getLinkedObject(True).Shape
    plc = obj.Placement if sub is None else sub.Placement * obj.Placement
    local = plc.inverse().multVec(target_world)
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


seat = child(bay, "parachute_seat")
ret = child(bay, "low_chute_ret")
lower = None
for o in ebay.Group:
    if hasattr(o, "LinkedObject") and o.getLinkedObject(True).Document.Name == "lower_closure_v2":
        lower = o

# J6: e-bay lower closure (side 1) -> bay seat (side 2), at the seat top (station 352.5)
j6 = V(0, 0, -352.5)
fixed("Fixed_parachute_bay", "Fixed_parachute_bay_to_ebay",
      ref(ebay, lower.Name + ".", nearest_circle(ebay, lower, j6)),
      ref(bay, seat.Name + ".", nearest_circle(bay, seat, j6)))
# J8: bay retainer (side 1) -> mid_fuselage (side 2), edge kept
mid = A.getObject("mid_fuselage")
mid_ref = [mid, [mid_edge, mid_edge]]
mid_point = (UtilsAssembly.getGlobalPlacement(mid_ref) * UtilsAssembly.findPlacement(mid_ref, False)).Base
fixed("Fixed_mid_fuselage", "Fixed_mid_fuselage_to_parachute_bay",
      ref(bay, ret.Name + ".", nearest_circle(bay, ret, mid_point)), mid_ref)
# carbon rods: bay seat rod-hole circle (side 1) -> rod (side 2), edges kept on the rods
for i, edge in rod_edges.items():
    rod = A.getObject(f"carbon_rod_{i}")
    rod_ref = [rod, [edge, edge]]
    p = (UtilsAssembly.getGlobalPlacement(rod_ref) * UtilsAssembly.findPlacement(rod_ref, False)).Base
    fixed(f"Fixed_carbon_rod_{i}", f"Fixed_carbon_rod_{i}_to_parachute_bay",
          ref(bay, seat.Name + ".", nearest_circle(bay, seat, p)), rod_ref)
# the e-bay joint to the seat was the only one on lower_closure: nothing else to repair

A.recompute()
result = asm.solve()
A.recompute()
print("removed joints:", removed)
print("solve", result, "| bay at", bay.Placement.Base, bay.Placement.Rotation.Angle)
moved = [n for n, p in before.items()
         if (A.getObject(n).Placement.Base - p.Base).Length > 1e-6
         or abs((A.getObject(n).Placement.Rotation * p.Rotation.inverted()).Angle) % 6.283185307 > 1e-6]
print("parts moved:", moved or "none")
