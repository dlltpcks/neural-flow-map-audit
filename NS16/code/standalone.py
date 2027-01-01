"""A self-contained degree-seven polynomial in the 512 physical sensor readings.
Required runtime: NumPy. A coefficient bundle, a field array and output path are the
only data operands. No models, fitting, activations, target data or simulators.
Example: python -I standalone.py coefficients.npz X.npy replays.npz [gate_seed]
Input is already in the archived sensor order. See README for dimensions.
"""
import numpy as np
import sys, time
from pathlib import Path
def polynomial(terms,coef,K):
    # fused triangular convolution, p[d] stores complete degrees d..K.
    n=terms.shape[0]; assert n==K-1
    p=terms
    z=np.zeros_like(terms)
    for d in range(2,K+1):
        h=K-d+1
        q=p[:h]*terms[0]
        for r in range(1,h):q[r:]+=p[:h-r]*terms[r]
        z[d-2:]+=q*coef[d-2]
        p=q
    return z
def gates(k,sq,coef,perm,units,rows,rnd):
    # unit rescaling and permutation convert the source into the native order
    # solely for a matched disturbance. No neural parameter is required.
    ans=np.zeros((len(rows),sq.shape[1]))
    for ctl in range(9):
        ix=np.flatnonzero((rows[:,1]==k)&(rows[:,2]==ctl))
        if not len(ix):continue
        raw=-coef[0]*sq[ix]/units
        if ctl:
            n=raw.shape[1]
            rng=np.random.default_rng(int(rnd)+13*k+ctl)
            raw=raw[:,rng.permutation(n)]*rng.choice([-1.,1.],n)
        ans[ix]=raw*units
    return ans
def compute(A,X,K=7,rows=None,rnd=0):
    assert K==7 and X.ndim==2 and X.shape[1]==512 and np.isfinite(X).all()
    if rows is None:rows=np.full((len(X),3),-1,dtype=np.int64)
    R=X@A['L']+A['offset'];Z=X@A['P']
    n=len(R);q=[];displaced=np.zeros((n,512));quadratics=[]
    direct=np.zeros_like(R);opposite=np.zeros_like(R);permuted=np.zeros_like(R)
    allterms=np.zeros((K-1,n,512),dtype=np.float64)
    for j in range(4):
        sli=slice(j*512,(j+1)*512);coef=A['coef'][:,sli];right=A['mix'][sli]
        t=np.zeros((K-1,n,512),dtype=np.float64)
        t[0]=Z[:,sli]
        for i,v in enumerate(q):
            t[1:]+=(v[:-1].reshape(-1,512)@A['pair%d%d'%(i,j)]).reshape(K-2,n,512)
        z=polynomial(t,coef,K)
        if np.any(rows[:,1]==j):
            perm=A['perm'][j];units=A['units'][j]
            delta=gates(j,t[0]**2,coef,perm,units,rows,rnd)
            z[0]+=delta
            ix=np.flatnonzero(rows[:,1]==j)
            displaced[np.ix_(ix,perm)]=delta[ix]/units
        q.append(z)
        o=(z.reshape(-1,512)@right).reshape(K-1,n,512)
        allterms+=o
        quadratics.append(o[0])
        if j>0:
            opposite+=(4*coef[0]*t[0]*t[1])@right
            permuted+=(2*coef[0]*t[0]*(np.roll(t[1],1,axis=-1)-t[1]))@right
        direct+=(t[0]**3*coef[1])@right
    ans=dict(y1=R,y2=R+allterms[0],y3=R+allterms[:2].sum(0),y5=R+allterms[:4].sum(0),y7=R+allterms.sum(0))
    ans.update(reverse=ans['y3']-opposite,permute=ans['y3']+permuted,local=ans['y2']+direct,gate=displaced)
    for j,v in enumerate(quadratics):ans['q%d'%j]=v
    return ans
def main():
    t0=time.monotonic()
    assert 'torch'not in sys.modules and 'scipy'not in sys.modules
    with np.load(sys.argv[1],allow_pickle=False)as f:A={k:f[k] for k in f.files}
    X=np.load(sys.argv[2],allow_pickle=False)
    req=[(i,-1,0)for i in range(len(X))]
    if len(sys.argv)>4:
        req+=[(i,k,j)for k in range(4)for j in range(9)for i in range(min(len(X),64 if j else 256))]
    rows=np.asarray(req,dtype=np.int64)
    outs=dict(rows=rows)
    n=len(X)
    for st in range(0,len(rows),128):
        sl=rows[st:st+128]
        a=compute(A,X[sl[:,0]],rows=sl,rnd=int(sys.argv[4])if len(sys.argv)>4 else 0)
        for k,v in a.items():
            count=(len(rows) if k in ['gate','y3','y7'] else n)
            if st>=count:continue
            if k not in outs:outs[k]=np.empty((count,512))
            outs[k][st:st+len(v)]=v[:max(0,count-st)]
    assert all(np.isfinite(h).all() for h in outs.values())
    assert 'torch'not in sys.modules and 'scipy'not in sys.modules
    with open(sys.argv[3],'xb') as f:np.savez(f,**outs)
    print('numpy',np.__version__,'no models',len(X),len(rows),round(time.monotonic()-t0,3),flush=True)
if __name__=='__main__':main()
