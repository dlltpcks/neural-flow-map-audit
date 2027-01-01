"""Independent re-evaluation of three paired test/validation cohorts and fresh reconstruction panels.
Usage: python core.py OUTPUT_FOLDER [S02 ...]. CPU and GPU use float64. No data from the reference simulator.
"""
from flows import *
def galerkin(f,c,sub=16):
    # Deliberately different implementation: no FFT in either RHS or velocity synthesis.
    k=np.concatenate([wave,-wave])
    norm2=(k*k).sum(1)
    g={tuple(p):j for j,p in enumerate(k)}
    pairs=sorted((g[tuple(s)],i,j) for i,p in enumerate(k) for j,q in enumerate(k)
                 if tuple(s:=p+q) in g)
    out,i,j=np.array(pairs).T
    dest,places=np.unique(out,return_index=True)
    assert np.array_equal(dest,np.arange(120))
    coef=(k[i,1]*k[j,0]-k[i,0]*k[j,1])/norm2[i]
    def rhs(z):
        return np.add.reduceat(coef[:,None]*z[i]*z[j],places,axis=0)-f.desc['nu']*norm2[:,None]*z
    z=np.concatenate([c,c.conj()],1).T
    ds=.01/sub
    for _ in range(sub):
        a=rhs(z);b=rhs(z+ds*.5*a);e=rhs(z+ds*.5*b);d=rhs(z+ds*e)
        z=z+ds/6*(a+2*b+2*e+d)
    xy=np.indices((16,16)).reshape(2,-1)
    phase=np.exp(2j*np.pi/16*(k@xy))
    U=1j*k[:,[1,0]]*np.array([1,-1])/norm2[:,None]
    matrix=(phase[:,:,None]*U[:,None,:]).reshape(120,-1)
    pos=np.random.default_rng(f.desc['order']).permutation(256)
    return T(np.ascontiguousarray((z.T@matrix).real.reshape(len(c),256,2)[:,pos].reshape(len(c),-1)))
def bootstrap(err,seed,reps=4000):
    # Paired indices within a single fixed training replicate, no pooling across seeds.
    rng=np.random.default_rng(seed)
    a=np.asarray(err).T;n=len(a);r=[]
    for _ in range(reps//100):
        s=a[rng.integers(n,size=(100,n))].sum(1)
        P=(s[:,1:]/s[:,:1])**.5
        r.append(np.column_stack((P,P[:,1:]/P[:,:1])))
    return np.quantile(np.concatenate(r),[.025,.975],axis=0).T.tolist()
def ratio(a,b):
    return float((sq(a).sum()/sq(b).sum()).sqrt())
def run(tag):
    f=Fluid(tag);D=f.desc;mods={k:Map(tag,k) for k in design[tag]['models']}
    R={k:{} for k in mods}
    extra={}
    for name in ['test','val']:
        u=draw(D['seed'][name],6000)
        x=f.inputs(u); y=f.truth(u)
        err=[host(sq(y-x))]
        for k,m in mods.items():
            z=m.run(x)
            err.append(host(sq(z-y)))
            r=R[k];r['P' if name=='test' else 'V']=ratio(z-y,y-x)
            if name=='test':
                r['K'],r['Z']=host((f.ratio(x,z)>0).sum(0)).tolist()
                r['outside']=rel(z-(z@f.V.T)@f.V,z-y)
        if name=='test':
            end=64
            ref=galerkin(f,u[:end])
            extra['direct64']=rel(ref-y[:end],y[:end]-x[:end])
            extra['max_direct']=float((ref-y[:end]).abs().max())
            extra['test_max_ref']=host(f.ratio(x,y).max(0).values).tolist()
            extra['boot']=bootstrap(err,92060800+f.idx)
            extra['boot_order']=[*mods]+[k+'/N1L6' for k in list(mods)[1:]]
            print(tag,'direct vs FFT / step',extra['direct64'],flush=True)
    u=draw(1531020001+1000*f.idx,2048)
    x=f.inputs(u);y=f.truth(u)
    for k,m in mods.items():
        r=R[k];z=m.run(x);q=m.series(x)
        r['fresh_P']=ratio(z-y,y-x)
        d,gates=m.local(x)
        r['local']=rel(d,z-y);r['cross']=rel(q[2]-d,z-y)
        r['terms']=[rel(j,z-y) for j in q]
        r['QsumErr']=0.
        for order in (1,2,3,4,5,7):
            a=sum(q[:order],m.y0)
            r['C'+str(order)]=rel(a-z,z-x)
            r['E'+str(order)]=rel(a-z,z-y)
        r['local_only_E']=rel(sum(q[:2],m.y0)+d-z,z-y)
        r['neg_cross_E']=rel(sum(q[:2],m.y0)+2*d-q[2]-z,z-y)
        r.update(I3=[],I7=[],share=[],motion=[])
        Y=0
        for i in range(4):
            t=q[1];gate=(i,gates[i])
            g=-gates[i]
            for l in range(i+1,4):g=(g@m.W[l])*m.a[l][1]
            proj=(g@m.W[4])*m.s;Y=Y+proj
            r['share'].append(float((proj*t).sum()/sq(t).sum()))
            gate=(i,gates[i][:256])
            diff=m.run(x[:256],gate=gate)-z[:256]
            r['motion'].append(rel(diff,z[:256]-x[:256]))
            modified=m.series(x[:256],gate=gate)
            for order in (3,7):
                estimate=sum(b-c[:256] for b,c in zip(modified[:order],q[:order]))
                r['I'+str(order)].append(rel(estimate-diff,diff))
        r['QsumErr']=rel(Y-q[1],q[1])
        print(tag,k,'P',r['P'],'E3',r['E3'],'I3',max(r['I3']),flush=True)
    baseline=json.loads((home/'archive.json').read_text())[tag]
    diff={}
    for field in ['P','V','K','Z','C3','C7','E3','E7','I3','I7']:
        diff[field]=float(max(np.max(abs(np.asarray(R[k][field])-np.asarray(baseline[k][field])))for k in R))
    extra['abs_differences']=diff
    print(tag,'absolute discrepancies',diff,flush=True)
    return dict(rows=R,extra=extra,environment=stamp())
if __name__=='__main__':
    for tag in (sys.argv[2:] or list(design)):
        v=run(tag);save(Path(sys.argv[1])/'core',tag,v)
        x=v['extra'];assert x['direct64']<1e-8 and max(x['test_max_ref'])<0
        assert max(x['abs_differences'].values())<1e-9,x['abs_differences']
        assert max(t['QsumErr'] for t in v['rows'].values())<1e-10
