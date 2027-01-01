"""Linear diverging scales. Columns two and three share exactly one range."""
from artwork import Graphic,read,ink,sub,axis,white,teal,orange
import numpy as np
q=read('example_outputs')
assert q['row']==0 and q['tag']=='S02'
T=np.array(q['truth']);X=np.array(q['input'])
def family(k):
    s=q['spec'][k];F=np.array(s['original']);U=np.array(s['interpolated'])
    assert np.isclose(s['E'],np.linalg.norm(U-F)/np.linalg.norm(F-T),rtol=1e-11)
    cols=np.stack([T-X,F-T,U-T,U-F])
    return cols[...,0].transpose(0,2,1)[:,::-1,:],s['E']
pair=[family(k)for k in ['N1L6','N1LE']]
z=np.stack([v[0]for v in pair]);mx=np.abs(z).max(axis=(0,2,3));mx[1:3]=max(mx[1:3])
def diverge(t,dark=False):
    if dark:zero=[21,39,59];lo=[79,188,255];hi=[255,156,76]
    else:zero=[244,245,245];lo=[7,81,145];hi=[177,55,12]
    edge=np.array(lo if t<0 else hi)
    return '#%02X%02X%02X'%tuple(np.rint(np.array(zero)*(1-abs(t))+edge*abs(t)).astype(int))
def svg():
    g=Graphic(980,343)
    for i,(lab,c)in enumerate([('A',teal),('J',orange)]):
        y=35+i*142
        g.txt(9,y+50,lab,c,23,True)
        g.txt(9,y+78,'Residual E',sub,16)
        g.txt(9,y+104,'%.2f%%'%(pair[i][1]*100),ink,21,True)
    for j,lab in enumerate(['Solver update','Model error','Cubic error','Cubic − model']):
        x=169+j*208
        g.txt(x+66,22,lab,ink,18,True,'middle')
        for i in (0,1):
            y0=35+i*142
            for y,x0 in np.ndindex(16,16):
                g.rect(x+x0*8.25,y0+y*8.25,8.31,8.31,diverge(z[i,j,y,x0]/mx[j]))
        g.txt(x+67,335,'±%.3g'%mx[j],sub,16,False,'middle')
    g.end('endpoint')
if __name__=='__main__':svg()
