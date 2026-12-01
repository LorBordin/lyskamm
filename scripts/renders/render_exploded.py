"""Exploded view: every part pulled apart along the axis, shells, fins, rods and screws pulled outward.

flatpak run org.blender.Blender -b --factory-startup -P "$PWD/scripts/renders/render_exploded.py" -- [--preview]
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True

from mathutils import Vector  # noqa: E402

import props   # noqa: E402
import studio  # noqa: E402

GAP = 48  # mm between neighbouring groups
SHELL_OUT, FIN_OUT, ROD_OUT, SCREW_OUT = 34, 30, 55, 16

# nose -> tail; the e-bay core (closures, rods, electronics) stays together
ORDER = ('nose', 'ebay_top', 'ebay_core', 'seat', 'piston', 'retainer', 'mid', 'bulkhead', 'lower', 'tail')
# the piston rests deep inside the seat: it needs this much more to come out, and so does all that follows
EXTRA = {'piston': 55, 'retainer': 30}
PART_GROUP = {'nose_cone': 'nose', 'upper_closure': 'ebay_top', 'parachute_seat': 'seat', 'seat_plug': 'seat',
              'piston': 'piston', 'low_chute_ret': 'retainer', 'mid_fuselage': 'mid', 'upper_retainer': 'bulkhead',
              'lower_fuselage': 'lower', 'rear_transition': 'tail'}
BAY_HW = ('ret_', 'terminal', 'j7_socket')


def group_of(name, group):
    if name in PART_GROUP:
        return PART_GROUP[name]
    if name.startswith('upper_fin'):
        return 'mid'
    if name.startswith('lower_fin'):
        return 'lower'
    if group == 'parachute_bay':
        if 'piston_' in name:
            return 'piston'
        return 'retainer' if any(k in name for k in BAY_HW) else 'seat'
    return 'ebay_core'


objects = studio.load()
offset, total = {}, 0   # CAD +Z is toward the nose
for g in ORDER:
    total -= GAP + EXTRA.get(g, 0)
    offset[g] = total + GAP
rod_shift = (offset['seat'] + offset['tail']) / 2

shell_side = {}
for part in studio.manifest()['parts']:
    name, (x0, y0, _, x1, y1, _) = part['name'], part['bbox']
    if name not in objects:
        continue
    obj = objects[name]
    centre = Vector(((x0 + x1) / 2, (y0 + y1) / 2, 0))
    if name.startswith('carbon_rod'):
        # drawn alongside the lower stack they run through
        obj.location = centre.normalized() * ROD_OUT + Vector((0, 0, rod_shift))
        continue
    move = Vector((0, 0, offset[group_of(name, part['group'])]))
    if '_shell' in name or part['group'] == 'logo':
        side = Vector((0, 1 if part['group'] == 'logo' or (y0 + y1) > 0 else -1, 0))
        move += side * SHELL_OUT + Vector((0, 0, offset['ebay_top'] / 3 if name.startswith('upper') else 0))
        shell_side[name] = (side, move)
    elif '_fin_' in name:
        move += centre.normalized() * FIN_OUT
    obj.location = move

# screws float just outside the hole they belong to
screwed = [(p['name'], p['bbox']) for p in studio.manifest()['parts']
           if p['name'] in ('nose_cone', 'mid_fuselage', 'lower_fuselage', 'parachute_seat') or '_shell' in p['name']]
made = props.screws(shank=5)
for i, s in enumerate(studio.manifest()['screws']):
    pos, d = Vector(s['pos']), Vector(s['dir'])
    for name, (x0, y0, z0, x1, y1, z1) in screwed:
        if z0 <= pos.z <= z1 and x0 - 1 <= pos.x <= x1 + 1 and y0 - 1 <= pos.y <= y1 + 1:
            move = objects[name].location + d * SCREW_OUT
            for obj in made[3 * i:3 * i + 3]:
                obj.location = obj.location + move
            break
    else:
        raise RuntimeError('screw without a part at %s' % list(pos))

studio.pose(nose_up_deg=12, roll_deg=62)
everything = list(objects.values()) + made
studio.stage(everything, gap_mm=30)
studio.camera(everything, -14, 14, 120, 2000, 900, margin=1.03)
studio.finish('exploded', 2000, 900)
