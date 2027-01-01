"""Standalone measurement-only inverse. No Navier-Stokes solver, loss terms, labels or hidden edit."""
import numpy as np
import sys,os,hashlib,json,time,math
from pathlib import Path
import torch
import torch.nn.functional as F
device='cuda'
def t(x):return torch.as_tensor(x,dtype=torch.float64,device=device)
def host(z):return z.detach().cpu().numpy()
def eye(n):return torch.eye(n,dtype=torch.float64,device=device)
def ip(a,b):return (a*b).sum((-1,-2),keepdim=True)
def nv(a):return ip(a,a).sqrt()
def val(a):return host(a).flatten().tolist()
def skew(x):return (x-x.mT)*.5
def densities(z):
    h=torch.exp(-.5*z*z)/math.sqrt(2*math.pi)
    return torch.special.ndtr(z)+z*h,(2.-z*z)*h,(z**3-4.*z)*h
def fingerprint(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def build(a,n,kind,prec,negative):
    V=t(a['V']);U=float(a['U'])
    W=[t(a['W%d'%j]).T.contiguous()for j in range(5)]
    b=[t(a['b%d'%j])for j in range(5)]
    X=t(a['X'][:n])
    obs=t(a[kind][:,:n])
    if prec==32:obs=obs.float().double()
    assert len(X)==n and obs.shape[1:]==(n,V.shape[0])
    zero=t(np.zeros(512))
    h=X/U;J=V/U
    linear,quad,cube=h,torch.zeros_like(h),torch.zeros_like(h)
    for i in range(3):
        z=zero@W[i]+b[i];zero=F.gelu(z)
        h=F.gelu(h@W[i]+b[i])
        p,s,c=densities(z);J=(J@W[i])*p
        lin=linear@W[i];q=quad@W[i]
        cube=(cube@W[i])*p + (lin*q)*s + lin**3*c/6.
        quad=q*p+.5*lin.square()*s
        linear=lin*p
    TT=h@W[3]+b[3];r=zero@W[3]+b[3]
    B=W[4]*U;R=B@V.T
    slope,curv,third=densities(r)
    A=torch.cat([(B*slope[:,None])@V.T,(J@W[3]).T,(zero@W[3])[:,None]],1)
    Q,s,_=torch.linalg.svd(A/A.norm(dim=0).clamp_min(1.e-55),full_matrices=True)
    Z=Q[:,A.shape[1]:].contiguous()
    assert float((A.T@Z).norm()/A.norm())<1.e-11
    WZ=W[3]@Z
    if kind=='C3':
        P=linear@W[3]
        baseline=(((cube@W[3])*slope+P*(quad@W[3])*curv+P**3*third/6)@B)@V.T
        L=quad@WZ
        signal=P*curv
    elif kind=='Y':
        baseline=((F.gelu(TT)@W[4]+b[4])*U)@V.T
        # Subtract the rest and first-order terms in the known kernel.
        L=(h-zero-linear)@WZ
        signal=densities(TT)[0]-slope
    else:raise ValueError(kind)
    residual=obs-baseline
    if negative:residual=residual.roll(31,dims=1)
    return Z,WZ,L,R,signal,residual,TT,slope
def invchol(X):
    n=X.shape[-1]
    ch=torch.linalg.cholesky((X+X.mT)*.5)
    return torch.linalg.solve_triangular(ch.mT,eye(n).expand_as(ch),upper=True)
def fit(data,kind,whiten,steps,iters,tol,orth):
    Z,WZ,L,R,signal,Y,TT,sl=data
    n,d=L.shape
    I=eye(d)[None].expand(len(Y),d,d).clone()
    O=I
    # Output preconditioning accounts for the scale of the readout.
    if whiten>0:
        v,e=torch.linalg.eigh(R.T@R)
        H=e*(v**(-.5*whiten))
        R=R@H;Y=Y@H
    G=Z.T@((R@R.T)*(signal.T@signal/n))@Z
    C=invchol(G)
    Lw=L@invchol(L.T@L)
    scales=(Lw.square().sum(1).sqrt()*signal.norm(dim=1))
    weight=(scales.median()/scales).clamp(.15,6.)[:,None]
    traces=[]
    R0=F.gelu(TT) if kind=='Y'else None
    def evaluate(O,grad=False):
        move=((L@(O-I))@Z.T)
        if kind=='C3':
            fx=move*signal
            g=signal[None]
        else:
            # Subtraction cancels analytically after applying R. Do not assume true
            # functional linearity of the perturbed velocity.
            fx=F.gelu(TT+move)-R0-move*sl
            g=densities(TT+move)[0]-sl if grad else None
        return fx@R,g
    base=nv(Y*weight)
    for outer in range(steps):
        pred,ds=evaluate(O,True)
        rhs=(Y-pred)*weight
        obs0=nv(rhs)
        left=(L@O)*weight if orth else L[None]*weight
        if orth:
            A=left@C
            lam,W=torch.linalg.eigh(A.mT@A)
            if float(lam.min())<=0:raise ArithmeticError('whitening')
            T=C@W
            D=Z@T
            X=left@T
            Xi=((lam[:,:,None]+lam[:,None,:])*.5).rsqrt()
            def expand(p):return skew(p)*Xi
            def mapback(q):return skew(q)*Xi
            def to_matrix(x):return skew(T@expand(x)@T.mT)
        else:
            T=invchol(left.mT@left);D=Z@C;X=left@T
            def expand(p):return p
            def mapback(p):return p
            def to_matrix(x):return T@x@C.T
        def fw(k):return (((X@expand(k))@D.mT)*ds)@R
        def adj(y):return mapback(X.mT@(((y@R.T)*ds)@D))
        # Conjugate gradients on the normal system in transformed coordinates.
        y=adj(rhs);p=y
        u=torch.zeros_like(y)
        yn=ip(y,y);y0=yn
        log=[]
        for i in range(iters):
            v=fw(p)
            alpha=yn/ip(v,v).clamp_min(1.e-155)
            u=u+alpha*p
            y=y-alpha*adj(v)
            yn2=ip(y,y)
            p=y+(yn2/yn.clamp_min(1.e-155))*p
            yn=yn2
            if i in (0,7) or (i+1)%20==0 or i==iters-1:
                rr=(yn/y0.clamp_min(1.e-155)).sqrt()
                log.append([i+1,val(rr)])
                if float(rr.max())<=tol:break
        K=to_matrix(u)
        # A Cayley retraction stays on the rotation family. Choose the step from observed values only.
        best=O;loss=obs0;rate=torch.zeros_like(loss)
        for j in [1.,.5,.25,.125]:
            nxt=O@torch.linalg.solve(I-.5*j*K,I+.5*j*K) if orth else O+j*K
            out,_=evaluate(nxt)
            test=nv((Y-out)*weight)
            good=test<loss
            best=torch.where(good,nxt,best);loss=torch.where(good,test,loss)
            rate=torch.where(good,j,rate)
            if j==1. and float(rate.min())>0:break
        traces.append(dict(before=val(obs0/base),after=val(loss/base),gn=log,norm=val(nv(K)),alpha=val(rate)))
        O=best
        if float(rate.max())==0:break
    ans=O-I
    assert torch.isfinite(ans).all()
    return ans,traces
def run(file,folder,spec):
    name,kind,n,b,w,j,it,tol,orth,neg=spec.split(':')
    dest=Path(folder);dest.mkdir(exist_ok=True,parents=True)
    out=dest/(name+'.npz');log=out.with_suffix('.json')
    if log.exists():
        r=json.loads(log.read_text());assert r['input']==fingerprint(file)and r['spec']==spec and r['out']==fingerprint(out)
        return
    tic=time.monotonic()
    with np.load(file,allow_pickle=False) as p:
        u=build(p,int(n),kind,int(b),int(neg))
    k,stats=fit(u,kind,float(w),int(j),int(it),float(tol),int(orth))
    Z,WZ=u[:2]
    displacement=WZ@k@Z.T
    with out.open('xb')as stream:np.savez_compressed(stream,estimated=host(k),Z=host(Z))
    body=dict(script=fingerprint(__file__),input=fingerprint(file),spec=spec,
       stats=stats,norm=val(nv(displacement)),out=fingerprint(out),seconds=time.monotonic()-tic,stamp=time.time())
    with log.open('x')as stream:json.dump(body,stream,allow_nan=False)
    print(name,'elapsed',round(body['seconds'],2),'observed',np.round(stats[-1]['after'],8),flush=True)
if __name__=='__main__':
    torch.use_deterministic_algorithms(True);torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    for s in sys.argv[3:]:run(sys.argv[1],sys.argv[2],s)
