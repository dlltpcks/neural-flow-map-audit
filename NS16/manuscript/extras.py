"""Field and scale controls for the extended results. Only released evidence is used."""
from artwork import *
import numpy as np
def field():
    f=Graphic(940,244)
    q=read('field_examples')['K_J']
    assert q['row']==6367 and q['block']==0 and len(q['waves'])==13
    X,Y=np.meshgrid(2*np.pi*np.arange(16)/16,2*np.pi*np.arange(16)/16,indexing='ij')
    W,u,v=[np.zeros_like(X)for _ in range(3)]
    for i,j,a,b in q['waves']:
        z=(a+1j*b)*np.exp(1j*(i*X+j*Y))
        W+=2*z.real
        u+=2*(1j*j*z/(i*i+j*j)).real
        v+=2*(-1j*i*z/(i*i+j*j)).real
    def color(t):
        orig=np.array([27.,42.,64.])
        goal=np.array([255.,140.,80.])if t>0 else np.array([68.,180.,233.])
        return '#%02x%02x%02x'%tuple(np.round(orig+abs(t)**.8*(goal-orig)).astype(int))
    f.txt(1,16,'a   Input',fs=17,b=True)
    peak=np.max(np.abs(W));scale=12.7/np.sqrt(np.max(u*u+v*v));cell=10.95
    for a,b in np.ndindex(16,16):
        f.rect(2+cell*a,26+cell*(15-b),cell+.13,cell+.13,color(W[a,b]/peak))
    for a in range(1,16,2):
        for b in range(1,16,2):
            x=2+cell*(a+.5);y=26+cell*(15.5-b)
            dx,dy=scale*u[a,b],-scale*v[a,b]
            h=min(2.85,math.hypot(dx,dy)*.45)
            ang=math.atan2(dy,dx);ex=x+dx/2;ey=y+dy/2
            f.line(x-dx/2,y-dy/2,ex,ey,white,1.1)
            for t in (ang-.57,ang+.57):f.line(ex,ey,ex-h*math.cos(t),ey-h*math.sin(t),white,1.)
    for j in range(87):f.rect(2+2*j,208,2.1,6,color((j-43)/43))
    for x,t,align in [(2,f'−{peak:.1f}','start'),(88,'Vorticity','middle'),(177,f'+{peak:.1f}','end')]:
        f.txt(x,233,t,sub,13.7,False,align)
    series=['Reference','A original','J original']
    for j,title in enumerate(['b   Energy change (ppm)','c   Enstrophy change (ppm)']):
        l=337+318*j;label=275
        f.txt(l-7,16,title,fs=17,b=True)
        span=250 if not j else 1100;rt=40 if not j else 160
        trans=lambda val:l+256.*(val+span)/(span+rt)
        for tick in ([-200,-100,0]if j==0 else [-1000,-500,0]):
            s=trans(tick)
            f.line(s,30,s,202,axis if tick==0 else grid,1.6 if tick==0 else 1)
            f.txt(s,229,str(tick).replace('-','−'),sub,14.4,False,'middle')
        for i,(val,description) in enumerate(zip([q['solver'][j],q['choices']['A']['parent'][j],q['choices']['J']['parent'][j]],series)):
            y=60+i*57
            col=[ink,teal,orange][i]
            if j==0:f.txt(209,y+4,description,col,16,True)
            x=trans(val);mark=trans(0)
            f.line(mark,y,x,y,col,4.5)
            f.dot(x,y,6.7,col)
            t=('%+.2f'%val).replace('-','−')
            wide=(mark-x)>82
            f.txt(x+(12 if wide else -11),y-11,t,col,15.2,True,'start'if wide else 'end')
    f.end('example')
def scales():
    f=Graphic(940,308)
    with open(root/'numbers/scale.csv')as h:obs=list(csv.DictReader(h))
    summary=read('scale')
    arms=['A6','A1','J6','J1','R6'];palette=[teal,blue,orange,'#A43A65',sub]
    for x,t in [(109,'a   Network vs. flow'),(549,'b   Cubic vs. network')]:f.txt(x,19,t,fs=18,b=True)
    f.txt(0,56,'Fit',sub,15,True)
    f.txt(109,56,'Update error P (%)',sub)
    f.txt(549,56,'Reconstruction error C₃ (%)    ·    log scale',sub)
    for j,arm in enumerate(arms):
        y=86+j*38
        f.txt(2,y+6,arm,palette[j],17,True)
        if j%2:f.rect(65,y-17,861,34,'#F5F8FA')
    for i,(x0,vals,field) in enumerate([(109,[0,50,100,150],'P'),(547,[.001,.1,10,1000,100000],'C3')]):
        def x(v):return x0+(340*v/190 if not i else 352*(math.log10(v)+3)/8)
        f.txt(x0+375,55,'',sub)
        for t in vals:
            ref=t==(10 if i else 100)
            f.line(x(t),66,x(t),264,axis if ref else grid,1.8 if ref else .96,'4 3' if ref else 'none')
            f.txt(x(t),289,f'{t:g}' if t<1 else f'{t:,}',sub,14.6,False,'middle')
        for j,arm in enumerate(arms):
            y=86+j*38;rows=[r for r in obs if r['arm']==arm]
            assert len(rows)==21
            for a,r in enumerate(rows):
                value=float(r[field])*100;xx=x(value)
                assert x0<=xx<=x0+357,(arm,field,value)
                f.dot(xx,y+((a*8)%21-10)*1.24,3.1,palette[j],white,.55)
            m=summary[arm]['mean'][field]*100
            xx=x(m)
            f.line(xx,y-14,xx,y+14,ink,2.5)
    f.end('scale')
if __name__=='__main__':field();scales()
