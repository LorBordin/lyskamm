"""Recovery cutaway: parachute bay sectioned along the axis, in launch configuration (nose to the right).

Props: packed parachute, cords, the two charges and their leads (not modelled in CAD).
flatpak run org.blender.Blender -b --factory-startup -P "$PWD/scripts/renders/render_recovery.py" -- [--preview]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True

import props   # noqa: E402
import studio  # noqa: E402

PRINTED = ('lower_closure', 'conductor_plug', 'parachute_seat', 'seat_plug', 'low_chute_ret', 'piston')
HARDWARE = ('female_eye', 'washer_eye', 'pin_strip', 'socket_strip', 'terminal', 'ret_', 'piston_', 'brass')


def wanted(name):
    if name in PRINTED:
        return True
    # e-bay brass rods stay out: only the parachute-bay ones cross this view
    if 'brass' in name:
        return name.startswith('parachute_bay')
    return any(k in name for k in HARDWARE)


objects = studio.load()
parts = {p['name']: p for p in studio.manifest()['parts']}
studio.keep(objects, lambda n: wanted(n) and (parts[n]['group'] == 'parachute_bay' or parts[n]['bbox'][5] < -335))
for name, key in (('piston', 'accent'), ('seat_plug', 'petg'), ('conductor_plug', 'petg')):
    studio.assign(objects[name], key)
# section: take away the half toward the camera (CAD +X); bought hardware stays whole
for name in PRINTED:
    studio.cut(objects[name], (0, -40, -700), (40, 40, -300))

extra = [
    props.packed_chute(-528, -428, 18.5),
    # kevlar: retainer eye -> piston, then piston eye -> parachute
    props.cord('kevlar_low', [(0, 0, -582), (3, 3, -570), (-2, 0, -561), (0, 0, -553)], 1.6, 'kevlar'),
    props.cord('kevlar_up', [(0, 0, -536), (4, 5, -531), (0, 0, -524)], 1.6, 'kevlar'),
    # elastic cord: parachute -> knot -> Y-bridle to the two eyes on the e-bay rods
    props.cord('elastic', [(0, 0, -432), (6, -6, -420), (-3, 4, -410), (0, 0, -402)], 2.4, 'elastic'),
]
for side in ('a', 'b'):
    x0, y0, z0, x1, y1, z1 = parts['hw_female_eye_' + side]['bbox']
    eye = ((x0 + x1) / 2, (y0 + y1) / 2, z0 + 2.5)
    extra.append(props.cord('bridle_' + side, [(0, 0, -402), (eye[0] * 0.55, eye[1] * 0.55, -399), eye],
                            1.6, 'kevlar'))
# two charges taped near the centre of the retainer, leads down through the e-match holes
for i, y in enumerate((-8.0, 8.0)):
    extra.append(props.cylinder('charge_%d' % i, (-3, y, -573), 4.2, 13, 'charge'))
    extra.append(props.cylinder('charge_cap_%d' % i, (-3, y, -565.5), 4.4, 2.5, 'plastic'))
    extra.append(props.cord('lead_%d' % i, [(-3, y, -579), (-3, y * 0.9, -588), (-3, y * 0.75, -596),
                                           (-3, y * 0.75, -606)], 0.9, 'elastic'))

studio.pose(nose_up_deg=0, roll_deg=90)   # CAD +X toward the camera, conductors on top
everything = list(objects.values()) + extra
studio.stage(everything, gap_mm=14)
studio.camera(everything, -12, 17, 120, 2000, 800, margin=1.07)
studio.finish('recovery', 2000, 800)
