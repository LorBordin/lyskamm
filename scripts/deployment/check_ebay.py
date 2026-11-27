"""Check assemblies/ebay_asm.FCStd (read-only). Run in the FreeCAD GUI.

1. interference between every pair of links; 2. radial M2 screw holes, shells vs closures;
3. clearances; 4. open paths (static ports, switch slot).
"""
import itertools
import math
import os

import FreeCAD as App
import Part

PATH = "/home/lorenzo/projects/lyskamm/assemblies/ebay_asm.FCStd"
SHELLS = ["upper_shell", "upper_shell_logo", "lower_shell_switch", "lower_shell_ports"]
CLOSURES = ["upper_closure", "mid_closure", "lower_closure"]

doc = App.listDocuments().get("ebay_asm") or App.openDocument(PATH)
shapes = {o.Name: Part.getShape(o) for o in doc.Objects if o.TypeId == "App::Link"}
print("links:", len(shapes), " invalid:", [n for n, s in shapes.items() if not s.isValid()])

print("--- interference (> 0.001 mm3)")
hits = 0
for (a, sa), (b, sb) in itertools.combinations(shapes.items(), 2):
    if not sa.BoundBox.intersect(sb.BoundBox):
        continue
    common = sa.common(sb)
    if common.Volume > 0.001:
        bb = common.BoundBox
        hits += 1
        print(f"  {a} x {b}: {common.Volume:.3f} mm3, station {-bb.ZMax:.2f}..{-bb.ZMin:.2f}, "
              f"x {bb.XMin:.2f}..{bb.XMax:.2f}, y {bb.YMin:.2f}..{bb.YMax:.2f}")
print("  pairs:", hits)


def radial_holes(shape, radii):
    """(station, angle deg, diameter) of cylinder faces whose axis is radial."""
    out = set()
    for face in shape.Faces:
        s = face.Surface
        if s.__class__.__name__ != "Cylinder" or abs(s.Axis.z) > 1e-4 or not radii(s.Radius):
            continue
        c = face.BoundBox.Center
        out.add((round(-s.Center.z, 2), round(math.degrees(math.atan2(c.y, c.x)) % 360, 1),
                 round(2 * s.Radius, 2)))
    return out


print("--- M2 screw holes (station, angle, diameter)")
inserts = set()
for n in CLOSURES:
    inserts |= radial_holes(shapes[n], lambda r: 1.0 <= r <= 1.6)
matched = 0
for n in SHELLS:
    for station, angle, d in sorted(radial_holes(shapes[n], lambda r: 1.05 <= r <= 1.15)):
        near = [h for h in inserts if abs((h[1] - angle + 180) % 360 - 180) < 3 and abs(h[0] - station) < 1]
        if near:
            h = min(near, key=lambda h: abs(h[0] - station))
            off = math.hypot(h[0] - station, math.radians((h[1] - angle + 180) % 360 - 180) * 29)
            matched += 1
            if off > 0.1:
                print(f"  {n} {station} {angle}: offset {off:.2f} mm to insert {h}")
        else:
            print(f"  {n}: no insert behind hole at station {station}, {angle} deg, d {d}")
print("  shell holes with an insert behind:", matched)


def gap(a, others):
    return min((shapes[a].distToShape(shapes[b])[0], b) for b in others if b != a)


print("--- smallest clearances (mm, to)")
names = list(shapes)
shells = SHELLS
for n in ["hw_easymini", "hw_lipo_battery", "hw_slide_switch", "altimeter_disc"]:
    d, b = gap(n, shells)
    print(f"  {n} -> shell: {d:.2f} ({b})")
d, b = gap("hw_lipo_battery", ["lower_closure"] + [x for x in names if x.startswith("hw_female")])
print(f"  battery -> lower closure: {d:.2f}")
bare = [x for x in names if x.startswith(("hw_m3", "hw_standoff", "hw_washer", "hw_m2", "hw_female"))]
for i in range(1, 5):
    d, b = gap(f"hw_brass_rod_{i}", bare + ["hw_lipo_battery", "hw_slide_switch", "hw_easymini"])
    print(f"  brass rod {i} -> nearest bare metal / part: {d:.2f} ({b})")
for side in "ab":
    for a, bs in ((f"hw_standoff_10_5{side}", ["hw_lipo_battery"]),
                  (f"hw_standoff_35_4{side}", ["hw_easymini"])):
        print(f"  {a} -> {bs[0]}: {gap(a, bs)[0]:.2f}")

print("--- open paths (blocking volume of a probe, 0 = open)")


def probe(angle, station, d, r0, r1):
    direction = App.Vector(math.cos(math.radians(angle)), math.sin(math.radians(angle)), 0)
    return Part.makeCylinder(d / 2, r1 - r0, App.Vector(0, 0, -station) + direction * r0, direction)


for angle in (90, 210, 330):
    p = probe(angle, 315.0, 1.9, 22.0, 31.0)
    blockers = {n: round(s.common(p).Volume, 3) for n, s in shapes.items() if s.common(p).Volume > 0.001}
    print(f"  static port {angle} deg (r 22..31): {blockers or 0}")
lever = shapes["hw_slide_switch"].BoundBox
print(f"  switch lever reaches y {lever.YMax:.2f} (shell inner 28.0, outer 30.0)")

print("--- extent")
total = Part.makeCompound(list(shapes.values())).BoundBox
print(f"  station {-total.ZMax:.2f}..{-total.ZMin:.2f}")

print("--- half-shells slide on sideways (max overlap over the path, mm3)")
for n, sign in (("upper_shell", -1), ("upper_shell_logo", 1), ("lower_shell_switch", 1), ("lower_shell_ports", -1)):
    worst = 0.0
    for travel in (0.2, 0.5, 1, 2, 3, 4, 6, 10, 20):
        moved = shapes[n].translated(App.Vector(0, sign * travel, 0))
        for other, s in shapes.items():
            if other not in SHELLS and moved.BoundBox.intersect(s.BoundBox):
                worst = max(worst, moved.common(s).Volume)
    print(f"  {n}: {worst:.3f}")

print("--- standoff columns: gap at each contact (mm)")
for side in "ab":
    chain = ["upper_closure", f"hw_standoff_45_1{side}", f"hw_standoff_45_2{side}", f"hw_washer_mid_fore_{side}",
             "mid_closure", f"hw_washer_mid_aft_{side}", f"hw_standoff_40_3{side}", f"hw_standoff_35_4{side}",
             "altimeter_disc", f"hw_standoff_10_5{side}", "lower_closure", f"hw_washer_eye_{side}",
             f"hw_female_eye_{side}"]
    gaps = {f"{a} | {b}": round(shapes[a].distToShape(shapes[b])[0], 3) for a, b in zip(chain, chain[1:])}
    print(f"  side {side}: open contacts {({k: g for k, g in gaps.items() if g > 0.001}) or 'none'}")
