"""E-bay close-up: the lower bay without its half-shells (altimeter on its disc, rods, bulkheads).

flatpak run org.blender.Blender -b --factory-startup -P "$PWD/scripts/renders/render_ebay.py" -- [--preview]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True

import studio  # noqa: E402

TOP = -229   # CAD height: everything above the middle closure is left out

objects = studio.load()
parts = {p['name']: p for p in studio.manifest()['parts']}


def wanted(name):
    part = parts[name]
    if part['group'] != 'ebay' or '_shell' in name:
        return False
    return name.startswith('hw_m3_rod') or part['bbox'][2] < -240


studio.keep(objects, wanted)
for name in ('hw_m3_rod_a', 'hw_m3_rod_b'):
    studio.cut(objects[name], (-40, -40, TOP - 3), (40, 40, 0))
for name, key in (('altimeter_disc', 'accent'), ('conductor_plug', 'petg')):
    if name in objects:
        studio.assign(objects[name], key)

studio.pose(nose_up_deg=0, roll_deg=65)
everything = list(objects.values())
studio.stage(everything, gap_mm=14)
studio.camera(everything, 38, 24, 110, 1700, 935, margin=1.08)
studio.finish('ebay', 1700, 935)
