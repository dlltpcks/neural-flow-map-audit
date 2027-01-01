"""Sample empirical exceedance curves from the retained gain magnitudes."""
from artwork import *
import sys
import numpy as np
folder=Path(sys.argv[1])if len(sys.argv)>1 else root.parent/'evidence'/'results'/'margins'
with (root/'numbers'/'severity.csv').open()as file:
    totals={(r['fit'],r['outcome']):r for r in csv.DictReader(file)if r['run']=='all'}
def vals(code,k):
    a=[]
    for tag in ('S02','S03','S04'):
        with np.load(folder/(tag+'.npz'),allow_pickle=False)as z:
            a.append(z[code+'_'+k][:,1])
    u=np.sort(np.concatenate(a))
    ref=totals[code,k]
    for z in [0,1,10,50,100]:assert len(u)-u.searchsorted(z,side='right')==int(ref['above'+str(z)])
    return u
def draw():
    f=Graphic(940,348)
    f.txt(1,22,"Gains above cutoff",ink,16,True)
    for i,(met,name,limit,ticks)in enumerate((
        ('K','a    Energy',350,[0,50,100,150,200,250,300,350]),
        ('Z','b    Enstrophy',1000,[0,200,400,600,800,1000]))):
        x0=63+480*i
        f.txt(x0-62,52,name,ink,18,True)
        X=lambda x:x0+380*x/limit
        Y=lambda y:275-math.log10(1+y)*39.9
        for y,l in [(0,'0'),(1,'1'),(10,'10'),(100,'100'),(1000,'1k'),(10000,'10k'),(100000,'100k')]:
            f.txt(x0-10,Y(y)+4,l,sub,14,False,'end')
            f.line(X(0),Y(y),X(limit),Y(y),axis if not y else grid,1)
        for x in ticks:
            f.line(X(x),Y(0)+1,X(x),Y(0)+5,axis,1.2)
            f.txt(X(x),Y(0)+23,x,sub,14,False,'middle')
        for j,code in enumerate(('A','J','A0','J0')):
            u=vals(code,met)
            xx=np.arange(0,limit+1,1)
            yy=len(u)-np.searchsorted(u,xx,side='right')
            endpos=min(len(xx),np.count_nonzero(yy)+1)
            dash='7 4'if len(code)>1 else'none'
            color=cols[code[0]]
            f.path([(X(a),Y(b))for a,b in zip(xx[:endpos],yy[:endpos])],color,2.8,dash)
            f.mark(X(0),Y(len(u)),code[0],4.9)
            if i==0:
                px=205+j*184
                f.line(px,17,px+30,17,color,2.7,dash)
                f.mark(px+15,17,code[0],4.75)
                f.txt(px+38,22,code[0]+' removed'if len(code)>1 else code+' original',ink,15)
        f.txt(X(limit/2),332,'Increase threshold (ppm)',sub,16,False,'middle')
    f.end('severity')
if __name__=='__main__':draw()
