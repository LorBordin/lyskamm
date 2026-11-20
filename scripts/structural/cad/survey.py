import os
import FreeCAD as App, Part, json, math
S=os.environ['LYS_CAD_WORK']  # work dir: copies of components/, assemblies/, parameters.FCStd in S/cad; output in S/out
info=json.load(open(S+'/out/links.json'))
res={}
for i in info:
    sh=Part.Shape(); sh.read('%s/out/%s.brep'%(S,i['name']))
    planes=[]; holes=[]
    for fi,f in enumerate(sh.Faces):
        s=f.Surface
        if isinstance(s,Part.Plane):
            n=f.normalAt(*f.Surface.parameter(f.CenterOfMass)) if False else s.Axis
            # orient by face
            u0,u1,v0,v1=f.ParameterRange; n=f.normalAt((u0+u1)/2,(v0+v1)/2)
            if abs(abs(n.z)-1)<1e-6:
                bb=f.BoundBox
                rin=min(math.hypot(v.X,v.Y) for v in f.Vertexes) if f.Vertexes else 0
                planes.append(dict(x=-f.CenterOfMass.z,dir='up' if n.z>0 else 'down',area=f.Area,rmax=max(abs(bb.XMax),abs(bb.XMin),abs(bb.YMax),abs(bb.YMin)),fi=fi))
        elif isinstance(s,Part.Cylinder):
            ax=s.Axis
            if abs(ax.z)<1e-3 and s.Radius<2.5:
                c=f.CenterOfMass; bb=f.BoundBox
                rs=[math.hypot(v.X,v.Y) for v in f.Vertexes]
                holes.append(dict(d=round(2*s.Radius,3),x=round(-s.Center.z,3),ang=round(math.degrees(math.atan2(c.y,c.x)),1),rmin=round(min(rs),2) if rs else None,rmax=round(max(rs),2) if rs else None))
            elif abs(abs(ax.z)-1)<1e-6:
                pass
    res[i['name']]=dict(planes=planes,holes=holes)
json.dump(res,open(S+'/out/survey.json','w'),indent=1)
