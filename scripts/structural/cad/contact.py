import os
import FreeCAD as App, Part, json, math
S=os.environ['LYS_CAD_WORK']  # work dir: copies of components/, assemblies/, parameters.FCStd in S/cad; output in S/out
info=json.load(open(S+'/out/links.json')); sv=json.load(open(S+'/out/survey.json'))
shp={}
for i in info:
    s=Part.Shape(); s.read('%s/out/%s.brep'%(S,i['name'])); shp[i['name']]=s
names=[i['name'] for i in info]
out=[]
for a in names:
  for b in names:
    if a>=b: continue
    A,B=shp[a],shp[b]
    if A.BoundBox.ZMin>B.BoundBox.ZMax+0.01 or B.BoundBox.ZMin>A.BoundBox.ZMax+0.01: continue
    tot={}
    for pa in sv[a]['planes']:
      for pb in sv[b]['planes']:
        if abs(pa['x']-pb['x'])<0.02 and pa['dir']!=pb['dir']:
          fa=A.Faces[pa['fi']]; fb=B.Faces[pb['fi']]
          try: c=fa.common(fb); ar=c.Area
          except Exception as e: ar=-1
          if ar>0.5:
            k=round(pa['x'],2); tot[k]=tot.get(k,0)+ar
    for k,v in tot.items():
      # which one is on the nose side: the part whose face points down (normal -z => faces the tail) at that plane
      out.append(dict(a=a,b=b,x=k,area=round(v,1)))
json.dump(out,open(S+'/out/contacts.json','w'),indent=1)
# sections
sec={}
for n,s in shp.items():
  rows=[]
  z0,z1=s.BoundBox.ZMin,s.BoundBox.ZMax
  x=math.ceil(-z1)+0.25
  while x< -z0:
    try:
      ws=s.slice(App.Vector(0,0,1),-x)
      if ws:
        f=Part.Face(Part.Compound(ws).Wires if False else ws, 'Part::FaceMakerBullseye') if False else None
        fm=Part.makeFace(ws,'Part::FaceMakerBullseye')
        A=fm.Area; m=fm.MatrixOfInertia; rows.append((round(x,2),round(A,2),round(m.A11,1),round(m.A22,1)))
    except Exception as e: rows.append((round(x,2),'err',str(e)[:40]))
    x+=1.0
  sec[n]=rows
json.dump(sec,open(S+'/out/sections.json','w'))
