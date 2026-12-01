"""Carbon rods: glassy airframe, the four rods highlighted in amber.

flatpak run org.blender.Blender -b --factory-startup -P "$PWD/scripts/renders/render_rods.py" -- [--preview]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True

import studio  # noqa: E402

ON_PATH = ('parachute_seat', 'low_chute_ret', 'mid_fuselage', 'upper_retainer', 'lower_fuselage', 'rear_transition')

objects = studio.load()
studio.keep(objects, lambda n: n in ON_PATH or n.startswith(('carbon_rod', 'upper_fin', 'lower_fin')))
glass = studio.ghost_material()
fin_glass = studio.ghost_material(color=(0.003, 0.12, 0.07), face=0.22, edge=0.8)
glow = studio.bpy.data.materials.new('ly_rod_highlight')
glow.use_nodes = True
bsdf = glow.node_tree.nodes['Principled BSDF']
bsdf.inputs['Base Color'].default_value = (0.9, 0.30, 0.01, 1)
bsdf.inputs['Emission Color'].default_value = (0.9, 0.28, 0.0, 1)
bsdf.inputs['Emission Strength'].default_value = 0.55
for name, obj in objects.items():
    obj.data.materials.clear()
    obj.data.materials.append(glow if name.startswith('carbon_rod') else fin_glass if '_fin_' in name else glass)

studio.pose(nose_up_deg=8, roll_deg=20)
everything = list(objects.values())
studio.stage(everything, gap_mm=25)
studio.camera(everything, -26, 16, 110, 2000, 900, margin=1.06)
studio.finish('carbon_rods', 2000, 900)
