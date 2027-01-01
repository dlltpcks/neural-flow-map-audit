"""Isolated coefficient edits. No neural weights file, neural runtime or solver supplied."""
from pathlib import Path
import sys,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from standalone import compute
assert not {'torch','scipy','flows','margins','orders'}.intersection(sys.modules)
with np.load('compiled.npz',allow_pickle=False)as z:base={k:z[k]for k in z.files}
x=np.load('x.npy',allow_pickle=False);assert x.shape==(2048,512)
out=np.zeros((3,3,len(x),512),dtype=np.float64)
for lo in range(0,len(x),128):
    p=x[lo:lo+128]
    parent=compute(base,p)
    for i,rows in enumerate(((1,),(3,5),(1,3,5))):
        a=base.copy();a['coef']=a['coef'].copy()
        for r in rows:a['coef'][r]=0.
        scores=compute(a,p)
        for j,k in enumerate(('y3','y5','y7')):
            out[i,j,lo:lo+128]=scores[k]-parent[k]
assert np.isfinite(out).all()
assert not np.any(out[1,0])and np.array_equal(out[0,0],out[2,0])
np.save('shift.npy',out,allow_pickle=False)
