"""Check assemblies/parachute_bay_asm.FCStd (read-only). Run in the FreeCAD GUI.

1. interference between every pair of links (and with the e-bay pin strip / lower closure at J6);
2. pin vs socket axes at J6 and J7, engagement; 3. J7 radial M2 holes, seat vs retainer inserts;
4. piston travel over the whole bay; 5. clearances (terminal block vs mid_fuselage, eyes vs piston).
"""
import itertools
import math

import FreeCAD as App
import Part

ROOT = "/home/lorenzo/projects/lyskamm"
PATH = f"{ROOT}/assemblies/parachute_bay_asm.FCStd"
V = App.Vector


def open_doc(path):
    name = path.rsplit("/", 1)[1][:-6]
    doc = App.listDocuments().get(name) or App.openDocument(path)
    if doc.Partial:
        doc.restore()
        doc = App.getDocument(name)
    return doc


doc = open_doc(PATH)
shapes = {o.Name: Part.getShape(o) for o in doc.Objects if o.TypeId == "App::Link"}
print("links:", len(shapes))

# neighbours from the main assembly frame: e-bay J6 parts and mid_fuselage (J8)
ebay_hw = open_doc(f"{ROOT}/components/e-bay/ebay_hardware.FCStd")
ebay = open_doc(f"{ROOT}/assemblies/ebay_asm.FCStd")
mid = open_doc(f"{ROOT}/components/mid_fuselage/mid_fuselage.FCStd")
mid_shape = Part.Shape(mid.getObject("Body").Shape)
mid_shape.Placement = App.Placement(V(0, 0, -607.5), App.Rotation(45, 0, 180))
neighbours = {
    "ebay.pin_strip": Part.Shape(ebay_hw.getObject("pin_strip").Shape),
    "ebay.lower_closure": Part.getShape(ebay.getObject("lower_closure")),
    "ebay.conductor_plug": Part.getShape(ebay.getObject("conductor_plug")),
    "ebay.female_eye_a": Part.Shape(ebay_hw.getObject("female_eye_a").Shape),
    "ebay.female_eye_b": Part.Shape(ebay_hw.getObject("female_eye_b").Shape),
    "mid_fuselage": mid_shape,
}

print("--- interference (> 0.001 mm3)")
hits = 0
pairs = list(itertools.combinations(shapes.items(), 2)) + \
    [(a, b) for a in shapes.items() for b in neighbours.items()]
for (a, sa), (b, sb) in pairs:
    if not sa.BoundBox.intersect(sb.BoundBox):
        continue
    common = sa.common(sb)
    if common.Volume > 0.001:
        bb = common.BoundBox
        hits += 1
        print(f"  {a} x {b}: {common.Volume:.3f} mm3, station {-bb.ZMax:.2f}..{-bb.ZMin:.2f}, "
              f"x {bb.XMin:.2f}..{bb.XMax:.2f}, y {bb.YMin:.2f}..{bb.YMax:.2f}")
print("  pairs:", hits)


def axial_cyls(shape, r_lo, r_hi):
    """(x, y, station min, station max) of cylinder faces parallel to the rocket axis."""
    out = []
    for f in shape.Faces:
        s = f.Surface
        if s.__class__.__name__ == "Cylinder" and abs(abs(s.Axis.z) - 1) < 1e-6 and r_lo <= s.Radius <= r_hi:
            bb = f.BoundBox
            out.append((round(s.Center.x, 3), round(s.Center.y, 3), round(-bb.ZMax, 2), round(-bb.ZMin, 2)))
    return sorted(set(out))


def pin_check(name, pins_shape, sockets_shape):
    pins = axial_cyls(pins_shape, 0.2, 0.3)
    holes = axial_cyls(sockets_shape, 0.45, 0.55)
    print(f"--- {name}: {len(pins)} pins, {len(holes)} socket holes")
    for x, y, s0, s1 in pins:
        h = min(holes, key=lambda h: math.hypot(h[0] - x, h[1] - y))
        off = math.hypot(h[0] - x, h[1] - y)
        engage = min(s1, h[3]) - max(s0, h[2])
        print(f"  pin ({x:.2f}, {y:.2f}): axis offset {off:.3f} mm, engagement {engage:.2f} mm")


pin_check("J6", neighbours["ebay.pin_strip"], shapes["hw_j6_socket_strip"])
pin_check("J7", shapes["hw_j7_pin_strip"], shapes["hw_j7_socket_strip"])


def radial_holes(shape, radii):
    out = set()
    for face in shape.Faces:
        s = face.Surface
        if s.__class__.__name__ != "Cylinder" or abs(s.Axis.z) > 1e-4 or not radii(s.Radius):
            continue
        c = face.BoundBox.Center
        out.add((round(-s.Center.z, 2), round(math.degrees(math.atan2(c.y, c.x)) % 360, 1),
                 round(2 * s.Radius, 2)))
    return out


print("--- J7 M2 holes: seat clearance vs retainer inserts (station, angle)")
inserts = radial_holes(shapes["low_chute_ret"], lambda r: 1.25 <= r <= 1.35)
seat_holes = {h for h in radial_holes(shapes["parachute_seat"], lambda r: 1.05 <= r <= 1.15) if h[0] > 585}
matched = 0
for station, angle, d in sorted(seat_holes):
    near = [h for h in inserts if abs((h[1] - angle + 180) % 360 - 180) < 3 and abs(h[0] - station) < 1]
    if near:
        h = near[0]
        off = math.hypot(h[0] - station, math.radians((h[1] - angle + 180) % 360 - 180) * 29)
        matched += 1
        if off > 0.1:
            print(f"  {station} {angle}: offset {off:.2f} mm")
    else:
        print(f"  no insert behind seat hole {station} {angle}")
print(f"  seat holes {len(seat_holes)}, with an insert behind: {matched}")

print("--- piston travel (step 1 mm, launch position -> out of the seat top)")
piston = shapes["piston"]
fixed = {n: shapes[n] for n in ("parachute_seat", "seat_plug", "hw_j6_socket_strip")}
worst = []
step, lift = 1.0, 0.0
seat_top = -shapes["parachute_seat"].BoundBox.ZMax          # station 352.5
while True:
    p = piston.copy()
    p.translate(V(0, 0, lift))
    for n, s in fixed.items():
        if p.BoundBox.intersect(s.BoundBox):
            vol = p.common(s).Volume
            if vol > 0.001:
                worst.append((round(lift, 1), n, round(vol, 3)))
    if -p.BoundBox.ZMin < seat_top - 1:
        break
    lift += step
print(f"  lift 0..{lift:.0f} mm: {'clear' if not worst else worst[:12]}")
print("  (vs seat, seat_plug, J6 socket strip; the closure leaves with the piston at separation)")

print("--- clearances (mm)")
print(f"  terminal block -> mid_fuselage: {shapes['hw_terminal_block'].distToShape(mid_shape)[0]:.2f}")
print(f"  ret nut/bolt -> mid_fuselage: {min(shapes[n].distToShape(mid_shape)[0] for n in ('hw_ret_nut', 'hw_ret_eye_bolt', 'hw_ret_washer')):.2f}")
print(f"  ret eye -> piston: {shapes['hw_ret_eye_bolt'].distToShape(piston)[0]:.2f}")
print(f"  piston nut -> ret eye: {shapes['hw_piston_nut'].distToShape(shapes['hw_ret_eye_bolt'])[0]:.2f}")
print(f"  J7 socket strip -> bay (retainer inner wall): "
      f"{shapes['hw_j7_socket_strip'].distToShape(shapes['piston'])[0]:.2f} to the piston")
