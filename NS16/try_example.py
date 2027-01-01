"""Compute two polynomials on three fixed S02 fields with NumPy alone.
Run from the distribution root with 'python -I -B try_example.py'.
Quantities are changes from the input, in parts per million, rounded after computation.
Reads the validation table only after both maps' outputs have been computed.
"""
import sys,json,hashlib
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'code'))
from standalone import compute
def use(path):
    with np.load(path,allow_pickle=False)as a:return {k:a[k] for k in a.files}
def estimate(folder):
    x=np.load(folder/'X.npy',allow_pickle=False)
    assert x.shape==(3,512) and np.isfinite(x).all()
    series={k:compute(use(folder/(k+'.npz')),x)for k in ('A','J')}
    z=use(folder/'basis.npz')
    def values(v):
        return np.column_stack(((v*v).sum(1),((v@z['V'].T)**2*z['weights']).sum(1)))
    r=values(x)
    outputs={};rows={}
    for lab,t in series.items():
        d=t['local']-t['y2']
        variants=dict(degree2=t['y2'],degree3=t['y3'],degree7=t['y7'],add_local=t['local'],add_cross=t['y3']-d)
        outputs[lab]={k:1e6*(values(v)/r-1.)for k,v in variants.items()}
        rows[lab]=hashlib.sha256(np.ascontiguousarray(t['y7']).tobytes()).hexdigest()
    assert not {'torch','flows','scipy'}.intersection(sys.modules)
    return z['indices'],outputs,rows
def main():
    if not __debug__:raise SystemExit('Keep checks enabled. Remove -O.')
    ids,y,rows=estimate(root/'example')
    print('Computed seventh-degree velocity digests before verification',rows)
    t=json.loads((root/'manuscript/numbers/field_examples.json').read_text())
    maxdiff=0.
    for i,key in enumerate(('K_A','Z_J','K_J')):
        r=t[key];assert int(ids[i])==r['row']
        print('\nS02 field',ids[i],'| solver K and Z changes (ppm):  %+.3f  %+.3f'%tuple(r['solver']))
        print('           degree 2     + local D     + cross H      degree 3      degree 7       original')
        for model in ('A','J'):
            parent=r['choices'][model]
            for variant,b in y[model].items():
                maxdiff=max(maxdiff,float(np.max(abs(b[i]-parent[variant]))))
            for j,quantity in enumerate(('K','Z')):
                scores=[y[model][s][i,j]for s in ('degree2','add_local','add_cross','degree3','degree7')]+[parent['parent'][j]]
                print(model,quantity,' '.join('%+13.3f'%v for v in scores))
                assert np.sign(scores[-1])==np.sign(scores[-2])
    assert maxdiff<1.e-4, maxdiff
    print('\nMaximum discrepancy from tabulated polynomial results (ppm): %.4g'%maxdiff)
    print('Verified 30 pairs of margins. Both single-component columns start from degree 2.')
if __name__=='__main__':main()
