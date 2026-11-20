import os
import FreeCAD as App, Part, json, os
S=os.environ['LYS_CAD_WORK']  # work dir: copies of components/, assemblies/, parameters.FCStd in S/cad; output in S/out
doc=App.openDocument(S+'/cad/assemblies/lyskamm_asm.FCStd')
for d in list(App.listDocuments().values()):
    for o in d.Objects: o.touch()
    d.recompute()
doc.recompute()
asm=doc.getObject('Assembly'); info=[]
for o in asm.Group:
    if o.TypeId!='App::Link': continue
    sh=o.Shape
    if sh.isNull(): print('NULL',o.Label); continue
    fn='%s/out/%s.brep'%(S,o.Name); sh.exportBrep(fn)
    bb=sh.BoundBox
    info.append(dict(name=o.Name,label=o.Label,src=o.LinkedObject.Document.Name,mass_g=getattr(o,'Mass_g',None),zmin=bb.ZMin,zmax=bb.ZMax,rmax=max(abs(bb.XMax),abs(bb.XMin),abs(bb.YMax),abs(bb.YMin)),vol=sh.Volume,com=list(sh.CenterOfMass)))
json.dump(info,open(S+'/out/links.json','w'),indent=1)
for i in sorted(info,key=lambda r:-r['zmax']): print('%-28s %-28s x %7.1f..%7.1f  vol %8.0f  m %s'%(i['label'],i['src'],-i['zmax'],-i['zmin'],i['vol'],i['mass_g']))
