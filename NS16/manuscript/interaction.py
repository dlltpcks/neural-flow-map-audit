"""Conditional intervals by training run. The contrast is (A0-A) minus (J0-J)."""
from artwork import *
with (root/'numbers'/'interaction.csv').open()as stream:
    r={(q['run'],q['measure']):q for q in csv.DictReader(stream)}
f=Graphic(940,177)
for i,(met,name,ticks)in enumerate([('K','a    Energy',[50000,53000,56000,59000]),('Z','b    Enstrophy',[4500,5000,5500,6000,6500])]):
    x0=481*i
    L=ticks[0];H=ticks[-1]
    X=lambda x:x0+58+(x-L)/(H-L)*302
    f.txt(x0,19,name,ink,18,True)
    for v in ticks:
        x=X(v);f.line(x,35,x,141,grid,1);f.txt(x,165,f'{v:,}',sub,15,False,'middle')
    for j,tag in enumerate(tags):
        y=52+j*37;a=r[tag,met]
        m,p,q=(float(a['interaction'+s])for s in ('','_lo','_hi'))
        assert p<m<q
        f.txt(x0, y+5,tag,ink,16)
        f.line(X(p),y,X(q),y,blue,2.8)
        for h in (p,q):f.line(X(h),y-6,X(h),y+6,blue,1.8)
        f.dot(X(m),y,6.4,blue)
        f.txt(x0+451,y+6,f'{m:,.0f}',ink,16,True,'end')
f.end('interaction')
