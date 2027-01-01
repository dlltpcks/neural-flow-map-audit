"""Output-only interpolation. This module receives a callable, input examples
and unlabelled points to forecast. It has no dependency on study-specific code.
The quadratic pair formula averages sums and differences; results need not
match the sum-only construction in the archive. Both agree through degree 3.
"""
import hashlib,math,itertools
import torch as t
def digest(x):
    return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
def frame(train):
    lam,Q=t.linalg.eigh(train.T@train)
    return Q[:,lam>lam[-1]*1e-8].T.contiguous()
def interpolate(forward,B,target,h=.5,batch=2048):
    d=len(B)
    dev=B.device
    z=target@B.T/h
    loss=float(t.linalg.vector_norm((z*h)@B-target)/t.linalg.vector_norm(target))
    counter=0
    check=hashlib.sha256()
    def read(p):
        nonlocal counter
        counter+=len(p)
        return forward(p*h)
    off=read(B[:1]*0)
    def symmetric(v):
        a,b=read(v),read(-v)
        return .5*(a-b),.5*(a+b)-off
    def add(y,x,coef):
        check.update(bytes.fromhex(digest(coef)))
        y.addmm_(x,coef)
    f1,f2=symmetric(B)
    fhigh,_=symmetric(B*2)
    diag=(fhigh*.5-f1)/3
    affine=z@(f1-diag)+off
    quad=(z*z)@f2
    rep=z.pow(3)@diag
    triple=t.zeros_like(rep)
    for x in (off,f1,f2,diag):check.update(bytes.fromhex(digest(x)))
    # Store odd pair residuals to reuse in the three-way inclusion/exclusion.
    ii,jj=t.triu_indices(d,d,1,device=dev)
    pos=t.full((d,d),-1,dtype=t.long,device=dev)
    pos[ii,jj]=t.arange(len(ii),device=dev)
    residual=[]
    for I,J in zip(ii.split(batch),jj.split(batch)):
        sop,sep=symmetric(B[I]+B[J])
        dop,dep=symmetric(B[I]-B[J])
        a=sop-f1[I]-f1[J]
        b=dop-f1[I]+f1[J]
        # The b component is -coef(iij)+coef(ijj). The a component is their sum.
        residual.append(a)
        cross=z[:,I]*z[:,J]
        add(quad,cross,(sep-dep)*.5)
        add(rep,cross*z[:,I],(a-b)*.5)
        add(rep,cross*z[:,J],(a+b)*.5)
    res=t.cat(residual)
    for ix in itertools.batched(itertools.combinations(range(d),3),batch):
        i,j,k=t.tensor(ix,device=dev).T
        obs,_=symmetric(B[i]+B[j]+B[k])
        val=obs-(f1[i]+f1[j]+f1[k])-(res[pos[i,j]]+res[pos[j,k]]+res[pos[i,k]])
        add(triple,z[:,i]*z[:,j]*z[:,k],val)
    assert counter==1+4*d+4*math.comb(d,2)+2*math.comb(d,3)
    parts=dict(affine=affine,quadratic=quad,repeated=rep,triple=triple)
    info=dict(axes=d,probes=counter,h=h,frame=digest(B),leak=loss,stream=check.hexdigest(),
              predictions={k:digest(r)for k,r in parts.items()})
    return info,parts
