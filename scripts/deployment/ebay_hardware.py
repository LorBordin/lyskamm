"""Build components/e-bay/ebay_hardware.FCStd: stand-in shapes of the bought e-bay hardware.

Run in the FreeCAD GUI. Rebuilds the whole file: edit the sizes here, not in the .FCStd.
Frame = lyskamm_asm: nose tip at origin, rocket axis -Z; "station" x = -z. 270 deg = -Y, rods at +-X.
GUESS marks sizes to be replaced after measuring the real part.
"""
import os

import FreeCAD as App
import Part

ROOT = "/home/lorenzo/projects/lyskamm"
PATH = os.path.join(ROOT, "components/e-bay/ebay_hardware.FCStd")

ROD_R = 23.4279
ROD_D = 3.0
ROD_TOP, ROD_END = 121.1, 380.9          # stations; 3.4 past the J6 face (377.5)
STANDOFF_AF = 5.0
STANDOFFS = [(140.0, 45), (185.0, 45), (249.9, 40), (289.9, 35), (327.5, 10)]  # (start station, length)
WASHERS = [125.6, 230.1, 249.4, 376.9]   # start stations: upper nut, mid fore, mid aft, J6 eye
WASHER_OD, WASHER_ID, WASHER_T = 7.0, 3.2, 0.5
NUT_AF, NUT_T, NUT_STATION = 5.5, 2.4, 123.2
EYE_BASE = 377.4                          # washer top on the J6 face
EYE_RING_OD, EYE_RING_ID, EYE_H, EYE_COLLAR_D, EYE_THREAD = 12.92, 7.0, 14.1, 7.0, 4.0

BRASS_D, BRASS_TOP, BRASS_END = 1.5, 322.0, 374.5
PLUG_R = 23.5
PIN_X = [-3.81, -1.27, 1.27, 3.81]
STRIP = (10.0, 2.5, 3.0)                  # measured 2026-12-14: 4-pin turned male strip body (length, radial, height)
PIN_D, PIN_OUT = 0.5, 3.5                 # pin D ~0.5 (estimated); PIN_OUT = 5 mm pin trimmed to 3.5 (tail 4 mm) before soldering

DISC_AFT = 327.5
BOARD = (20.3, 38.1, 1.6)                 # EasyMini outline (datasheet), long side along Y
BOARD_STATION = 321.0                     # boss tops
BOARD_HOLES = [(sx * 6.985, sy * 15.875) for sx in (-1, 1) for sy in (-1, 1)]
TERMINAL = (8.8, 6.5, 8.0)                # GUESS terminal block
CHIPS = (14.0, 18.0, 4.0)                 # GUESS component envelope
M2_HEAD = (3.8, 1.3)
M2_WASHER = (5.0, 0.3)
M2_LEN = 6.0
BATTERY = (20.0, 35.0, 6.0)               # GUESS 1S LiPo, 250 mAh size
SWITCH_BODY = (8.5, 4.6, 3.7)             # GUESS SS12D00: along X, radial, axial
SWITCH_Y = 21.6                           # inner face of the body
LEVER = (1.5, 3.3, 1.5)                   # GUESS
LEVER_STATION, LEVER_X = 329.4, 1.0
SWITCH_PIN = (0.5, 2.85, 0.5)             # GUESS


def v(x, y, station):
    return App.Vector(x, y, -station)


def cyl(d, s0, s1, x=0.0, y=0.0):
    """Cylinder parallel to the rocket axis from station s0 to s1."""
    return Part.makeCylinder(d / 2, s1 - s0, v(x, y, s1))


def box(dx, dy, s0, s1, x=0.0, y=0.0):
    """Box centred on (x, y) from station s0 to s1."""
    return Part.makeBox(dx, dy, s1 - s0, v(x - dx / 2, y - dy / 2, s1))


def hexagon(af, s0, s1, x=0.0, y=0.0):
    """Hex prism, two flats parallel to the X axis."""
    r = af / 3 ** 0.5
    pts = [App.Vector(x, y, -s1) + App.Rotation(App.Vector(0, 0, 1), 60 * i).multVec(App.Vector(r, 0, 0))
           for i in range(7)]
    return Part.Face(Part.makePolygon(pts)).extrude(App.Vector(0, 0, s1 - s0))


def eye(x):
    """Female eye: ring in the tangential (Y-axial) plane, collar on the washer."""
    ring_r = (EYE_RING_OD + EYE_RING_ID) / 4
    wire_r = (EYE_RING_OD - EYE_RING_ID) / 4
    centre = EYE_BASE + EYE_H - EYE_RING_OD / 2
    ring = Part.makeTorus(ring_r, wire_r, v(x, 0, centre), App.Vector(1, 0, 0))
    collar = cyl(EYE_COLLAR_D, EYE_BASE, EYE_BASE + EYE_THREAD, x)
    solid = ring.fuse(collar).cut(cyl(ROD_D, EYE_BASE, EYE_BASE + EYE_THREAD, x))
    return solid.removeSplitter()


def hardware():
    """Yield (label, shape)."""
    for side, x in (("a", ROD_R), ("b", -ROD_R)):          # a = 0 deg, b = 180 deg
        yield f"m3_rod_{side}", cyl(ROD_D, ROD_TOP, ROD_END, x)
        yield f"m3_nut_{side}", hexagon(NUT_AF, NUT_STATION, NUT_STATION + NUT_T, x).cut(
            cyl(ROD_D, NUT_STATION, NUT_STATION + NUT_T, x))
        for name, s0 in zip(("nut", "mid_fore", "mid_aft", "eye"), WASHERS):
            yield f"washer_{name}_{side}", cyl(WASHER_OD, s0, s0 + WASHER_T, x).cut(
                cyl(WASHER_ID, s0, s0 + WASHER_T, x))
        for i, (s0, length) in enumerate(STANDOFFS, 1):
            yield f"standoff_{length}_{i}{side}", hexagon(STANDOFF_AF, s0, s0 + length, x).cut(
                cyl(ROD_D, s0, s0 + length, x))
        yield f"female_eye_{side}", eye(x)

    for i, x in enumerate(PIN_X, 1):                       # conductor 1 is at +X
        xc = -x
        yield f"brass_rod_{i}", cyl(BRASS_D, BRASS_TOP, BRASS_END, xc, -PLUG_R)
    strip = box(STRIP[0], STRIP[1], BRASS_END, BRASS_END + STRIP[2], 0, -PLUG_R)
    for x in PIN_X:
        end = BRASS_END + STRIP[2]
        strip = strip.fuse(cyl(PIN_D, end, end + PIN_OUT, x, -PLUG_R))
    yield "pin_strip", strip.removeSplitter()

    top = BOARD_STATION - BOARD[2]
    board = box(BOARD[0], BOARD[1], top, BOARD_STATION)
    for hx, hy in BOARD_HOLES:
        board = board.cut(cyl(3.2, top, BOARD_STATION, hx, hy))
    for sy in (-1, 1):
        board = board.fuse(box(TERMINAL[0], TERMINAL[1], top - TERMINAL[2], top, 0,
                               sy * (BOARD[1] - TERMINAL[1]) / 2))
    board = board.fuse(box(CHIPS[0], CHIPS[1], top - CHIPS[2], top))
    yield "easymini", board.removeSplitter()
    for i, (hx, hy) in enumerate(BOARD_HOLES, 1):
        washer = cyl(M2_WASHER[0], top - M2_WASHER[1], top, hx, hy).cut(
            cyl(2.2, top - M2_WASHER[1], top, hx, hy))
        yield f"m2_washer_{i}", washer
        head = cyl(M2_HEAD[0], top - M2_WASHER[1] - M2_HEAD[1], top - M2_WASHER[1], hx, hy)
        shank = cyl(2.0, top - M2_WASHER[1], top - M2_WASHER[1] + M2_LEN, hx, hy)
        yield f"m2_screw_{i}", head.fuse(shank).removeSplitter()

    yield "lipo_battery", box(BATTERY[0], BATTERY[1], DISC_AFT, DISC_AFT + BATTERY[2])

    body_y = SWITCH_Y + SWITCH_BODY[1] / 2
    switch = box(SWITCH_BODY[0], SWITCH_BODY[1], DISC_AFT, DISC_AFT + SWITCH_BODY[2], 0, body_y)
    switch = switch.fuse(box(LEVER[0], LEVER[1], LEVER_STATION - LEVER[2] / 2, LEVER_STATION + LEVER[2] / 2,
                             LEVER_X, SWITCH_Y + SWITCH_BODY[1] + LEVER[1] / 2))
    for px in (-2.5, 0.0, 2.5):
        switch = switch.fuse(box(SWITCH_PIN[0], SWITCH_PIN[1], LEVER_STATION - 0.25, LEVER_STATION + 0.25,
                                 px, SWITCH_Y - SWITCH_PIN[1] / 2))
    yield "slide_switch", switch.removeSplitter()


COLOURS = {"m3": (0.75, 0.75, 0.78), "washer": (0.75, 0.75, 0.78), "female": (0.75, 0.75, 0.78),
           "m2": (0.75, 0.75, 0.78), "standoff": (0.55, 0.65, 0.85), "brass": (0.85, 0.65, 0.15),
           "pin": (0.15, 0.15, 0.15), "easymini": (0.1, 0.5, 0.2), "lipo": (0.85, 0.2, 0.2),
           "slide": (0.2, 0.2, 0.2)}


def build():
    doc = App.listDocuments().get("ebay_hardware")
    if doc is None and os.path.exists(PATH):
        doc = App.openDocument(PATH)
    if doc is None:
        doc = App.newDocument("ebay_hardware")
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
