"""Three paired contrasts inside each setting. The positions use the actual counts."""
from artwork import *
new=read('orders')
comparisons=[('P','Original'),('T','Higher odd only'),('C','Cubic only'),('CT','Both')]
def make():
 g=Graphic(934,239)
 for j,nm in enumerate(['a    Energy','b    Enstrophy']):
    offset=j*473
    start=offset+143
    x=lambda s:start+24.8*(s+4)
    g.txt(offset+1,18,nm,ink,18,True)
    g.txt(start+4,18,'Fewer in A',teal,15,True)
    g.txt(x(8)-4,18,'Fewer in J',orange,15,True,'end')
    for tick,lab in [(-4,'1/16'),(-2,'1/4'),(0,'1'),(2,'4'),(4,'16'),(6,'64'),(8,'256')]:
        g.line(x(tick),34,x(tick),198,grid if tick else ink,1.1 if tick else 1.65)
        g.txt(x(tick),220,lab,sub,14.4,False,'middle')
    for i,(key,label)in enumerate(comparisons):
        y=55+40*i
        g.txt(offset+1,y+5,label,ink,15.4,i==2)
        for l,t in enumerate(tags):
            w=new['runs']
            ratio=w[t+'A']['counts'][key][j]/w[t+'J']['counts'][key][j]
            r=math.log2(ratio)
            assert -4<r<8
            ypos=y+9*(l-1);c=teal if r<0 else orange
            g.line(x(0),ypos,x(r),ypos,c,1.85)
            g.dot(x(r),ypos,4.65,c,white,1.)
 g.end('orders')
if __name__=='__main__':make()
