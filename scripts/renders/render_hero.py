"""Hero picture: the whole rocket.

flatpak run org.blender.Blender -b --factory-startup -P "$PWD/scripts/renders/render_hero.py" -- [--preview] [--closeup]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True

import props   # noqa: E402
import studio  # noqa: E402

args = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []

objects = studio.load()
extra = props.screws()
studio.pose(nose_up_deg=9, roll_deg=24)
everything = list(objects.values()) + extra
studio.stage(everything)

if '--closeup' in args:
    # logo and screws, to check that both sit in the CAD features
    studio.camera([o for n, o in objects.items() if n.startswith('upper_shell')], -8, 12, 120, 1600, 1100)
else:
    studio.camera(everything, -16, 11, 110, 2000, 1000, margin=1.07)

preview = '--preview' in args or '--closeup' in args
out = os.path.join(studio.BUILD, 'preview', 'closeup.png' if '--closeup' in args else 'hero.png') if preview \
    else os.path.join(studio.REPO, 'docs', 'images', 'hero.png')
studio.render(out, samples=32 if preview else 256, scale=50 if '--preview' in args else 100)
print('RENDERED', out)
