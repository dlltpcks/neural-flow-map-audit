"""Pure vector, directly labelled figures. Run from this directory after generating numbers."""
from pathlib import Path
import json,math,csv,statistics as st
from html import escape
root=Path(__file__).resolve().parent
def read(n):return json.loads((root/'numbers'/(n+'.json')).read_text())
data=read('values');audit=read('audit')
tags=data['cohorts'];fam=data['mapping'];fresh=audit['fresh']['table']
D=root/'art';D.mkdir(exist_ok=True)
ink='#102D42';sub='#395369';axis='#677F92';grid='#D3DFE6';tone='#EEF4F7'
teal='#00786A';orange='#B44821';blue='#235A9E';violet='#6952A4';white='#FFFFFF'
cols=dict(A=teal,J=orange,B=violet,G=blue)
class Graphic:
 def __init__(self,w,h):
  self.s=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">']
 def txt(self,x,y,t,c=ink,fs=16,b=False,a='start'):
  self.s.append(f'<text x="{x:.3f}" y="{y:.3f}" fill="{c}" font-size="{fs}" font-weight="{700 if b else 400}" font-family="DejaVu Sans" text-anchor="{a}">{escape(str(t))}</text>')
 def rect(self,x,y,w,h,c,r=0):self.s.append(f'<rect x="{x:.3f}" y="{y:.3f}" width="{w:.3f}" height="{h:.3f}" rx="{r}" fill="{c}"/>')
 def line(self,x,y,a,b,c=grid,w=1,dash='none'):
  self.s.append(f'<line x1="{x:.3f}" y1="{y:.3f}" x2="{a:.3f}" y2="{b:.3f}" stroke-width="{w}" stroke="{c}" stroke-dasharray="{dash}"/>')
 def dot(self,x,y,r,c,outline=white,w=1.2):
  self.s.append(f'<circle cx="{x:.3f}" cy="{y:.3f}" r="{r}" fill="{c}" stroke="{outline}" stroke-width="{w}"/>')
 def mark(self,x,y,k,r=6):
  if k in 'AG':self.dot(x,y,r,cols[k])
  else:self.s.append(f'<path d="M{x-r:.3f} {y-r:.3f} h{2*r} v{2*r} h{-2*r}Z" fill="{cols[k]}" stroke="white" stroke-width="1.2"/>')
 def path(self,xy,c,w=2.7,dash='none'):
  a=' '.join(f'{x:.3f},{y:.3f}'for x,y in xy)
  self.s.append(f'<polyline points="{a}" fill="none" stroke="{c}" stroke-width="{w}" stroke-dasharray="{dash}"/>')
 def end(self,n):(D/(n+'.svg')).write_text('\n'.join(self.s+['</svg>'])+'\n')
def avg(key,fit):return st.mean(data['core'][s+fit][key]for s in tags)
def p0(k,s=''):return fresh[fam[k]+s]
def dotplot():
 f=Graphic(940,362)
 f.txt(0,19,'a    Prediction error ratio    J / A',fs=18,b=True)
 f.txt(479,19,'b    Excess energy increases    J − A',fs=18,b=True)
 f.txt(0,47,'Relative norm of one-step errors',sub)
 f.txt(479,47,'Extra cases per million input fields',sub)
 X=lambda z:68+(z-.996)/.006*362
 Y=lambda z:542+z/180*370
 for g,vals in [(X,[.996,.998,1,1.002]),(Y,[0,50,100,150])]:
  for a in vals:
   x=g(a);z=a in (0,1)
   f.line(x,78,x,274,axis if z else grid,1.7 if z else 1.1)
   f.txt(x,299,f'{a:.3f}'if g==X else a,sub,15,False,'middle')
 for i,t in enumerate(tags):
  v=data['paired'][t];y=108+68*i
  for g,dot,bnd,c,xx in [(X,v['ratio'],v['ci'],ink,0),(Y,v['tests'][0]['diff'],v['tests'][0]['ci'],orange,479)]:
   a,h=map(g,bnd)
   f.line(a,y,h,y,c,3)
   for x in (a,h):f.line(x,y-6,x,y+6,c,1.7)
   f.dot(g(dot),y,7,c)
   f.txt(xx,y+6,t,ink,16,True)
 f.line(0,322,940,322)
 f.txt(0,349,'Lower error for J',sub,15);f.txt(448,349,'Higher error for J',sub,15,False,'end')
 f.txt(479,349,'Equal counts',sub,15);f.txt(940,349,'More gains for J',sub,15,False,'end')
 f.end('matched')
def dose():
 f=Graphic(940,402)
 f.txt(0,18,'a    Energy gains',ink,18,True);f.txt(493,18,'b    Enstrophy gains',ink,18,True)
 for i,(k,label,x) in enumerate([('A','Alternating',0),('J','Joint, matched',222),('G','Gradient frame',470)]):
  f.mark(x+7,390,k,6);f.txt(x+23,396,label,cols[k],16,True)
 for j,x0 in enumerate([0,493]):
  X=lambda r:x0+73+r*175
  Y=lambda n:296-math.log10(1+n)*47
  for v in (0,10,100,1000,10000,100000):
   f.line(X(0),Y(v),X(2),Y(v))
   f.txt(X(0)-11,Y(v)+5,('0' if v==0 else f'{v:,}'),sub,14,False,'end')
  for v in (0,.5,1,1.5,2):
   f.line(X(v),56,X(v),297,axis if v==1 else grid,1.4 if v==1 else .8,'5,4' if v==1 else 'none')
   f.txt(X(v),323,str(v),ink if v==1 else sub,15,v==1,'middle')
  f.txt(X(1),348,'Original',ink,15,True,'middle')
  f.txt(X(0),348,'Removed',sub,15,False,'middle')
  f.txt(X(2)+22,348,'Doubled',sub,15,False,'end')
  for k in 'GJA':
   agg=audit['events']['totals']['dose'][fam[k]]['actual']
   r=data['temporal']['S02'+k]['dose']['doses']
   pairs=sorted(zip(r,[a[j]for a in agg]))
   # Vertical coordinate is log10(1+n). Tick labels indicate true counts.
   f.path([(X(u),Y(v))for u,v in pairs],cols[k],3.0,'7,4'if k=='G'else 'none')
   for u,v in pairs:f.mark(X(u),Y(v),k,5.2)
  f.txt(X(1)+10,67,'r = 1',axis,14)
 f.end('dose')
def errors():
 f=Graphic(940,351)
 f.txt(0,18,'a    Fraction of model error left unexplained',ink,17,True)
 f.txt(510,18,'b    Two contributions at degree three',ink,17,True)
 X=lambda d:78+(d-1)*59
 Y=lambda e:265-(math.log10(e)+9.5)*18.7
 for y,s in [(10,'10'),(.1,'0.1'),(.001,'0.001'),(1e-5,'10⁻⁵'),(1e-7,'10⁻⁷'),(1e-9,'10⁻⁹')]:
  f.txt(61,Y(y)+6,s,sub,14,False,'end');f.line(70,Y(y),442,Y(y))
 for d in (1,2,3,5,7):f.txt(X(d),289,d,sub,15,False,'middle')
 f.txt(253,315,'Polynomial degree',sub,16,False,'middle')
 for k in 'AJ':
  xy=[]
  for d in (1,2,3,5,7):
   vals=[data['polynomial'][t+k]['scores']['y'+str(d)]['E']for t in tags]
   xy.append((X(d),Y(max(vals))))
  f.path(xy,cols[k],2.5,'5,3'if k=='J' else 'none')
  for x,y in xy:f.mark(x,y,k,5.4)
 for j,k in enumerate('AJ'):
  f.mark(102+174*j,342,k);f.txt(120+174*j,348,('Alternating','Joint')[j],cols[k],16,True)
 for j,code in enumerate(('local','cross')):
  f.txt(510,66+134*j,('Local cubic','From earlier quadratics')[j],ink,16,True)
  for i,k in enumerate('AJ'):
   y=91+134*j+i*38
   value=avg(code,k)
   f.txt(511,y+6,k,cols[k],16,True)
   f.rect(540,y-10,value*570,20,cols[k],1)
   f.txt(554+value*570,y+6,f'{value:.3f}',ink,16,True)
 f.txt(510,317,'Norm divided by the network’s error',sub)
 f.end('errors')
def triad():
 f=Graphic(940,398)
 f.txt(0,19,'a    Cancellation in one output mode',ink,18,True)
 f.txt(543,19,'b    Movement on other pairs',ink,18,True)
 ex=data['mask']['S02J']['triad']
 f.txt(0,49,'J, S02   ·   rate of the real (3, 0) coefficient',sub,15)
 f.txt(543,49,'Largest ratio across 116 other pairs',sub,15)
 pos=lambda v:321+533*v
 for z in (-.2,0,.2):
  f.line(pos(z),75,pos(z),350,axis if z==0 else grid,1.4)
  f.txt(pos(z),373,'0' if not z else f'{z:+.1f}'.replace('-','−'),sub,15,False,'middle')
 for i,(title,v)in enumerate(zip(['p alone','q alone','p + q','Cut p in p + q','Cut q in p + q'],ex['raw']+[ex['A']['rate'][-1],ex['B']['rate'][-1]])):
  y=101+i*55
  f.txt(0,y+5,title,ink,16,i>=2)
  c=teal if v>0 else orange
  f.line(pos(0),y,pos(v),y,c,3);f.dot(pos(v),y,6,c)
  f.txt(pos(v)+(-10 if v>0 else 10),y-10,f'{v:+.4f}'.replace('-','−'),ink,15,False,'end'if v>0 else 'start')
 for i,c in enumerate(['A','B']):
  y=91+148*i
  f.txt(543,y,'Target '+('p' if not i else 'q'),ink,16,True)
  for j,z in enumerate(['post','pre']):
   v=ex[c][z];x=635
   f.txt(543,y+42+j*38,('After','Before')[j],sub,15)
   f.rect(x,y+25+j*38,255*v,21,(axis,teal)[j])
   f.txt(x+255*v+10,y+42+j*38,f'{v:.2%}',ink,16,True)
 f.txt(543,373,'After or before product mixing',sub,15)
 f.end('triad')
def edits():
 f=Graphic(940,340)
 x0=204; step=107
 for j,label in enumerate(['Training','External, parent-specific','Shared','Fixed movement']):
  x,w=[(0,1),(1,3),(4,1),(5,2)][j]
  f.txt(x0+(x+w*.5)*step,18,label,ink,15,True,'middle')
  f.line(x0+x*step+3,31,x0+(x+w)*step-3,31,axis,1.2)
 for j,label in enumerate(['28k','28k','2.1M','Full Q','2.1M','Train','Full Q']):
  f.txt(x0+(j+.5)*step,54,label,sub,15,False,'middle')
 for i,(k,label)in enumerate([('N1L6','A    Alternating'),('N1LE','J     Joint'),('N1LC','B    Joint best'),('N1GCP','G    Gradient'),('N3FC','J64    Continued')]):
  y=66+i*45
  f.txt(2,y+26,label,ink,16,True)
  for j,mode in enumerate(['chain','near','far','far','common','abs','abs']):
   v=audit['rotations']['cells'][k].get(mode)
   z=v['full_success' if j in (3,6) else 'success']if v else -1
   f.rect(x0+j*step+2,y,step-5,41,('#FFFFFF' if z<0 else tone if not z else '#C3E7DD' if z<7 else '#7FC5B2'if z<12 else teal),2)
   f.txt(x0+(j+.5)*step-1,y+27,'—'if z<0 else str(z),white if z==12 else ink,18,True,'middle')
 f.txt(2,322,'All eight signs attained, out of 12 attempts per cell. A dash indicates an untested arm.',sub,16)
 f.end('edits')
if __name__=='__main__':
 for gen in [dotplot,dose,errors,triad,edits]:gen()
