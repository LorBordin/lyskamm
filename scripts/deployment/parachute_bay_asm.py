"""Build assemblies/parachute_bay_asm.FCStd: the parachute-bay sub-assembly (printed parts + hardware stand-ins).

Run in the FreeCAD GUI, after parachute_bay_hardware.py. No joints: every link has a fixed placement in the
lyskamm_asm frame (nose tip at origin, rocket axis -Z), so the main assembly can link it as it is.
Seat and low_chute_ret placements are the ones of lyskamm_asm; piston in launch position (on the retainer).
"""
import os

import FreeCAD as App

ROOT = "/home/lorenzo/projects/lyskamm"
PATH = os.path.join(ROOT, "assemblies/parachute_bay_asm.FCStd")
V = App.Vector
SEAT_Z = -595.0                       # seat z 0 = station 595

PRINTED = {
    "parachute_seat": ("parachute_fuselage_seat/parachute_fuselage_seat_v2",
                       App.Placement(V(0, 0, SEAT_Z), App.Rotation())),
    "seat_plug": ("parachute_fuselage_seat/seat_plug",
                  App.Placement(V(0, -23.5, SEAT_Z + 9.0), App.Rotation())),
    "low_chute_ret": ("lower_chute_retainer/low_chute_ret",
                      App.Placement(V(0, 0, SEAT_Z - 12.5), App.Rotation(V(0, 0, 1), -90))),
    "piston": ("parachute_fuselage_seat/pistone",
               App.Placement(V(0, 0, SEAT_Z + 7.5), App.Rotation())),
}


def open_full(path):
    name = os.path.splitext(os.path.basename(path))[0]
    doc = App.listDocuments().get(name) or App.openDocument(path)
    if doc.Partial:
        doc.restore()
        doc = App.getDocument(name)
    return doc


def build():
    if os.path.exists(PATH):
        raise RuntimeError(PATH + " exists; delete it first to rebuild")
    sources = {n: open_full(f"{ROOT}/components/{f}.FCStd") for n, (f, _) in PRINTED.items()}
    hw = open_full(f"{ROOT}/components/parachute_fuselage_seat/parachute_bay_hardware.FCStd")

    doc = App.newDocument("parachute_bay_asm")
    doc.saveAs(PATH)                      # external links need a saved document
    asm = doc.addObject("Assembly::AssemblyObject", "parachute_bay")
    asm.Type = "Assembly"
    asm.newObject("Assembly::JointGroup", "Joints")

    def link(name, target, placement):
        obj = asm.newObject("App::Link", name)
        obj.LinkedObject = target
        obj.Label = name
        obj.Placement = placement

    for name, (_, placement) in PRINTED.items():
        link(name, sources[name].getObject("Body"), placement)
    for target in hw.Objects:
        link("hw_" + target.Name, target, App.Placement())
    doc.recompute()
    doc.save()
    return doc


if __name__ == "__main__":
    build()
