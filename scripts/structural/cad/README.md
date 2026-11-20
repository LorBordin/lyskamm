# CAD survey scripts (Task 1)

Read-only extraction of the load-path geometry from **copies** of the CAD (never the repo files):
```
W=<scratch dir>; mkdir -p $W/out && cp -r components assemblies parameters.FCStd $W/cad/   # cad/ = copies
export LYS_CAD_WORK=$W
FC=/tmp/.mount_FreeCA*/usr/bin/freecadcmd   # or ~/Applications/FreeCAD.AppImage freecadcmd
$FC export.py      # global BREP per assembly link + links.json (saved placements, no solve)
$FC survey.py      # planar ±Z faces and radial holes per part -> survey.json
$FC contact.py     # axial contact areas between neighbours -> contacts.json
$FC sections2.py   # area / I about the rocket axis every 1 mm (0.2 mm slabs) -> sections2.json
```
Results are summarised in `docs/projects/S_structural/load_path.md`.
