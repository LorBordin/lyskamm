import os
import FreeCAD as App, Part, json
S=os.environ['LYS_CAD_WORK']  # work dir: copies of components/, assemblies/, parameters.FCStd in S/cad; output in S/out
t=0.2  # slab thickness (mm)
info=json.load(open(S+'/out/links.json'))
shp={}
for i in info:
    s=Part.Shape(); s.read('%s/out/%s.brep'%(S,i['name'])); shp[i['name']]=s
rows=[]
x=0.5
while x<868:
    z=-x
    slab=Part.makeBox(200,200,t,App.Vector(-100,-100,z-t/2))
    for n,s in shp.items():
        bb=s.BoundBox
        if not (bb.ZMin<z<bb.ZMax): continue
        try:
            c=s.common(slab); V=c.Volume
            if V<1e-6: continue
            A=Ixx=Iyy=0.0
            for so in c.Solids:
                v=so.Volume; m=so.MatrixOfInertia; cm=so.CenterOfMass; a=v/t
                A+=a; Ixx+=(m.A11-v*t*t/12)/t + a*cm.y**2; Iyy+=(m.A22-v*t*t/12)/t + a*cm.x**2
            rows.append((round(x,1),n,round(A,2),round(Ixx,1),round(Iyy,1)))
        except Exception as e:
            rows.append((round(x,1),n,'err',str(e)[:60]))
    x+=1.0
json.dump(rows,open(S+'/out/sections2.json','w'))
print('done',len(rows))
