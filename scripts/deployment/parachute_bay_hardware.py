"""Build components/parachute_fuselage_seat/parachute_bay_hardware.FCStd: stand-ins of the bought parachute-bay hardware.

Run in the FreeCAD GUI. Rebuilds the whole file: edit the sizes here, not in the .FCStd.
Frame = lyskamm_asm: nose tip at origin, rocket axis -Z; "station" x = -z. 270 deg = -Y (conductors).
Seat frame: station = 595 - z_seat. GUESS marks sizes to be replaced after measuring the real part.
"""
import os

import FreeCAD as App
import Part

ROOT = "/home/lorenzo/projects/lyskamm"
PATH = os.path.join(ROOT, "components/parachute_fuselage_seat/parachute_bay_hardware.FCStd")

PLUG_R = 23.5
PIN_X = [-3.81, -1.27, 1.27, 3.81]       # 2.54 pitch, conductor 1 at +X
PIN_D, PIN_OUT = 0.5, 3.5                # pin D ~0.5 (estimated); 5 mm pin trimmed to 3.5 (as ebay_hardware)
PIN_STRIP = (10.0, 2.5, 3.0)             # measured 2026-12-14 (tail 4 mm)
SOCKET_STRIP = (10.0, 2.5, 3.0)          # measured 2026-12-14: flat top, body 3 + tail 4; holes >= 4 mm deep (reach into the tail)
SOCKET_HOLE_D = 1.0                      # GUESS
SOCKET_DEPTH = 4.0                       # measured: a pin goes in >= 4 mm (stops 0.5 short of full)

# J6: socket strip at the top of seat_plug (sockets flush with the plug top, station 378.5)
J6_SOCKET_TOP = 378.5
# Brass rods in the seat_plug grooves: from the J7 pin pocket floor to the bottom of the socket body (381.5; was 382.7 with the 4.2 body)
BRASS_D, BRASS_TOP, BRASS_END = 1.5, 381.5, 584.5
# J7: pin strip at the bottom of seat_plug (body 584.5..587.5, pins aft), socket strip in low_chute_ret
J7_PIN_BODY_TOP = 584.5
J7_SOCKET_TOP = 588.5                    # 1 mm below the retainer top face (587.5)

# low_chute_ret (station = 607.5 - z_local; local +X = main -Y)
RET_FLOOR, RET_BOTTOM = 595.0, 607.5     # bay floor (recess bottom), underside
TERMINAL = (14.0, 6.9, 8.8)              # datasheet 2026-12-14 (figures/terminal_block.png, 3-way drawing, 4-way = 4 x 3.5): tangential, radial, height; PCB pins 3.4 long, not modelled (kept: socket wires soldered to them)
TERMINAL_R, TERMINAL_SEAT = 13.6, 1.5    # centre radius (seat r 10..17.2), seat depth
EYE_RING_OD, EYE_RING_ID, EYE_H, EYE_COLLAR_D = 12.92, 7.0, 14.1, 7.0   # same eye as the e-bay (GUESS for these two)
EYE_SHANK_D = 3.0
WASHER_RET = (9.0, 3.2, 0.8)             # Ø9 washer under the retainer
WASHER_PISTON = (7.0, 3.2, 0.5)
NUT_AF, NUT_T = 5.5, 2.4

# piston (pistone.FCStd), resting on the retainer: bottom at station 587.5, length 40, top wall 5
PISTON_TOP, PISTON_ROOF = 547.5, 552.5


def v(x, y, station):
    return App.Vector(x, y, -station)


def cyl(d, s0, s1, x=0.0, y=0.0):
    """Cylinder parallel to the rocket axis from station s0 to s1."""
    return Part.makeCylinder(d / 2, s1 - s0, v(x, y, s1))


def box(dx, dy, s0, s1, x=0.0, y=0.0):
    """Box centred on (x, y) from station s0 to s1."""
    return Part.makeBox(dx, dy, s1 - s0, v(x - dx / 2, y - dy / 2, s1))


def hexagon(af, s0, s1, x=0.0, y=0.0):
    r = af / 3 ** 0.5
    pts = [App.Vector(x, y, -s1) + App.Rotation(App.Vector(0, 0, 1), 60 * i).multVec(App.Vector(r, 0, 0))
           for i in range(7)]
    return Part.Face(Part.makePolygon(pts)).extrude(App.Vector(0, 0, s1 - s0))


def eye_bolt(base, shank_end):
    """M3 eye bolt on the axis: ring above `base` (toward the nose), shank aft to `shank_end`."""
    ring_r = (EYE_RING_OD + EYE_RING_ID) / 4
    wire_r = (EYE_RING_OD - EYE_RING_ID) / 4
    centre = base - EYE_H + EYE_RING_OD / 2
    ring = Part.makeTorus(ring_r, wire_r, v(0, 0, centre), App.Vector(1, 0, 0))
    collar = cyl(EYE_COLLAR_D, base - 2.0, base)
    shank = cyl(EYE_SHANK_D, base, shank_end)
    return ring.fuse(collar).fuse(shank).removeSplitter()


def washer(dims, s0):
    od, id_, t = dims
    return cyl(od, s0, s0 + t).cut(cyl(id_, s0, s0 + t))


def nut(s0):
    return hexagon(NUT_AF, s0, s0 + NUT_T).cut(cyl(EYE_SHANK_D, s0, s0 + NUT_T))


def strip_with_pins(body_top):
    """Pin strip: body from body_top aft, pins out of its aft face."""
    end = body_top + PIN_STRIP[2]
    s = box(PIN_STRIP[0], PIN_STRIP[1], body_top, end, 0, -PLUG_R)
    for x in PIN_X:
        s = s.fuse(cyl(PIN_D, end, end + PIN_OUT, x, -PLUG_R))
    return s.removeSplitter()


def socket_strip(top):
    s = box(SOCKET_STRIP[0], SOCKET_STRIP[1], top, top + SOCKET_STRIP[2], 0, -PLUG_R)
    for x in PIN_X:
        s = s.cut(cyl(SOCKET_HOLE_D, top, top + SOCKET_DEPTH, x, -PLUG_R))
    return s


def hardware():
    """Yield (label, shape)."""
    yield "j6_socket_strip", socket_strip(J6_SOCKET_TOP)
    for i, x in enumerate(PIN_X, 1):
        yield f"brass_rod_{i}", cyl(BRASS_D, BRASS_TOP, BRASS_END, -x, -PLUG_R)
    yield "j7_pin_strip", strip_with_pins(J7_PIN_BODY_TOP)
    yield "j7_socket_strip", socket_strip(J7_SOCKET_TOP)
    # terminal block under the retainer at 270 deg, seated TERMINAL_SEAT deep
    yield "terminal_block", box(TERMINAL[0], TERMINAL[1], RET_BOTTOM - TERMINAL_SEAT,
                                RET_BOTTOM - TERMINAL_SEAT + TERMINAL[2], 0, -TERMINAL_R)
    # aft anchor: eye bolt on the bay floor, Ø9 washer + nut under the retainer
    yield "ret_eye_bolt", eye_bolt(RET_FLOOR, RET_BOTTOM + WASHER_RET[2] + NUT_T + 1.0)
    yield "ret_washer", washer(WASHER_RET, RET_BOTTOM)
    yield "ret_nut", nut(RET_BOTTOM + WASHER_RET[2])
    # piston eye: on the piston top, washer + nut inside the cavity
    yield "piston_eye_bolt", eye_bolt(PISTON_TOP, PISTON_ROOF + WASHER_PISTON[2] + NUT_T + 1.0)
    yield "piston_washer", washer(WASHER_PISTON, PISTON_ROOF)
    yield "piston_nut", nut(PISTON_ROOF + WASHER_PISTON[2])


COLOURS = {"j6": (0.15, 0.15, 0.15), "j7": (0.15, 0.15, 0.15), "brass": (0.85, 0.65, 0.15),
           "terminal": (0.1, 0.4, 0.8), "ret": (0.75, 0.75, 0.78), "piston": (0.75, 0.75, 0.78)}


def build():
    doc = App.listDocuments().get("parachute_bay_hardware")
    if doc is None and os.path.exists(PATH):
        doc = App.openDocument(PATH)
    if doc is None:
        doc = App.newDocument("parachute_bay_hardware")
    for label, shape in hardware():
        obj = doc.getObject(label) or doc.addObject("Part::Feature", label)
        obj.Shape = shape
        obj.Label = label
        if App.GuiUp:
            obj.ViewObject.ShapeColor = COLOURS[label.split("_")[0]]
    doc.recompute()
    if doc.FileName:
        doc.save()
    else:
        doc.saveAs(PATH)
    return doc


if __name__ == "__main__":
    build()
