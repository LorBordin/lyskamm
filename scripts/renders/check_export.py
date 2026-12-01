"""Check renders/build/manifest.json and its meshes. Usage: python3 scripts/renders/check_export.py"""
import json
import math
import os

BUILD = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'renders', 'build')


def radius(p):
    return math.hypot(p[0], p[1])


with open(os.path.join(BUILD, 'manifest.json')) as f:
    m = json.load(f)
parts = m['parts']
names = [p['name'] for p in parts]
assert len(set(names)) == len(names), 'duplicate part names'
assert sum(p['group'] != 'logo' for p in parts) == 84, 'expected 84 assembly parts'
assert sum(p['group'] == 'logo' for p in parts) == 7, 'expected 7 logo inserts'
for p in parts:
    assert os.path.getsize(os.path.join(BUILD, p['file'])) > 200, 'empty mesh: ' + p['name']

airframe = [p for p in parts if p['group'] == 'airframe']
length = max(p['bbox'][5] for p in airframe) - min(p['bbox'][2] for p in airframe)
assert 850 <= length <= 880, 'length %.1f' % length

for p in parts:
    if p['group'] in ('ebay', 'parachute_bay'):
        x0, y0, _, x1, y1, _ = p['bbox']
        assert max(-x0, x1, -y0, y1) <= 30.5, 'outside the airframe: ' + p['name']
    if p['group'] == 'logo':
        x0, y0, z0, x1, y1, z1 = p['bbox']
        assert -237.6 <= z0 and z1 <= -132.4, 'logo off its shell: ' + p['name']
        assert max(-x0, x1, -y0, y1) <= 30.1, 'logo proud of the shell: ' + p['name']

screws = m['screws']
assert screws and len(screws) % 8 == 0, '%d screws' % len(screws)
for s in screws:
    assert 28 <= radius(s['pos']) <= 30.5, 'screw radius %.2f' % radius(s['pos'])
print('OK: %d parts, %d screws, length %.1f mm' % (len(parts), len(screws), length))
