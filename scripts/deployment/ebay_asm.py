"""Build assemblies/ebay_asm.FCStd: the e-bay sub-assembly (printed parts + hardware stand-ins).

Run in the FreeCAD GUI, after ebay_hardware.py. No joints: every link has a fixed placement in the
lyskamm_asm frame (nose tip at origin, rocket axis -Z), so the main assembly can link it as it is.
"""
import os

import FreeCAD as App

ROOT = "/home/lorenzo/projects/lyskamm"
PATH = os.path.join(ROOT, "assemblies/ebay_asm.FCStd")
V = App.Vector


def plc(x=0.0, y=0.0, z=0.0, q=(0, 0, 0, 1)):
    return App.Placement(V(x, y, z), App.Rotation(*q))


H = 0.7071067811865476
LOWER_CLOSURE = plc(z=-352.5, q=(0, 0, -H, H))
RZ180_RX180 = App.Placement(V(0, 0, -242.5), App.Rotation(V(0, 0, 1), 180) * App.Rotation(V(1, 0, 0), 180))

# link name: (part folder file, placement)
PRINTED = {
    "upper_closure": ("upper_closure", plc(z=-132.5)),
    "upper_shell": ("fuselage", plc(z=-132.5, q=(1, 0, 0, 0))),
    "upper_shell_logo": ("fuselage_w_logo", plc(y=30, z=-185, q=(H, 0, 0, H))),
    "mid_closure": ("mid_closure", plc(z=-237.5, q=(1, 0, 0, 0))),
    "lower_shell_switch": ("lower_shell_switch", RZ180_RX180),
    "lower_shell_ports": ("lower_shell_ports", plc(z=-242.5, q=(1, 0, 0, 0))),
    "altimeter_disc": ("altimeter_disc", plc(z=-327.5)),
    "lower_closure": ("lower_closure_v2", LOWER_CLOSURE),
    "conductor_plug": ("conductor_plug", LOWER_CLOSURE.multiply(plc(x=23.5, z=-23.5))),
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
    sources = {n: open_full(f"{ROOT}/components/e-bay/{f}.FCStd") for n, (f, _) in PRINTED.items()}
    hw = open_full(f"{ROOT}/components/e-bay/ebay_hardware.FCStd")

    doc = App.newDocument("ebay_asm")
    doc.saveAs(PATH)                      # external links need a saved document
    asm = doc.addObject("Assembly::AssemblyObject", "ebay")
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
        link("hw_" + target.Name, target, plc())
    doc.recompute()
    doc.save()
    return doc


if __name__ == "__main__":
    build()
