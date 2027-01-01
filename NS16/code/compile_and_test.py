"""Compile path products, run the unmodified NumPy evaluator in an isolated interpreter,
freeze digests, then evaluate actual networks, controls and physical fields. No optimizer.
"""
from flows import *
import os,tempfile,subprocess,datetime
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def pack(m,seed):
    g=np.random.default_rng(seed)
    perm=np.array([g.permutation(512) for _ in range(4)])
    def scale():return T((1+g.random((4,512))*.25)*g.choice([-1.,1.],(4,512)))
    a,b=scale(),scale()
    z=dict(offset=host(m.y0),perm=perm,units=host(a))
    P=[];M=[];terms=[]
    L=th.eye(512,device=dev)/m.s
    for j,p in enumerate(perm):
        incoming=L@m.W[j];P.append(incoming[:,p]*b[j])
        L=incoming*m.a[j][1]
        terms.append(th.stack([m.a[j][r][p]*a[j]/b[j].pow(r) for r in range(2,8)]))
        R=th.eye(512,device=dev)[p]/a[j,:,None]
        for i in range(j+1,4):
            U=R@m.W[i]
            z[f'pair{j}{i}']=host(U[:,perm[i]]*b[i])
            R=U*m.a[i][1]
        M.append(R@(m.W[4]*m.s))
    z.update(P=host(th.cat(P,1)),mix=host(th.cat(M)),coef=host(th.cat(terms,1)),L=host(L@(m.W[4]*m.s)))
    return z
def evaluate(dest,tag,k):
    m=Map(tag,k);f=Fluid(tag)
    s=1531020000+f.idx*1000
    c=draw(s+1,2048)
    x=f.inputs(c)
    with tempfile.TemporaryDirectory(prefix='response_')as folder:
        p=Path(folder);script=home/'standalone.py'
        np.savez(p/'coefficients.npz',**pack(m,s+3))
        np.save(p/'X.npy',host(x))
        cmd=[sys.executable,'-I','-B',str(script),'coefficients.npz','X.npy','predictions.npz',str(s+2)]
        env=dict(PATH=os.environ['PATH'],OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
        subprocess.run(cmd,cwd=p,check=True,env=env)
        lock=dict(utc=utc(),tag=tag,k=k,script=sha(script),coefficients=sha(p/'coefficients.npz'),
                  input=sha(p/'X.npy'),predictions=sha(p/'predictions.npz'))
        save(dest,'commit',lock)
        with np.load(p/'predictions.npz',allow_pickle=False)as n:
            idx=n['rows'];res={key:T(n[key])for key in n.files if key!='rows'}
    # References first requested after the calculation above.
    at=utc();y=f.truth(c);z=m.run(x)
    info=json.loads((home/'archive.json').read_text())[tag][k]
    err={};scores={}
    keys=['y1','y2','y3','y5','y7','local','reverse','permute']
    high=sq(res['reverse'][:2048]-res['y3'][:2048]).argsort(descending=True,stable=True)[:512]
    q=res['y2']-res['y1']
    for h in keys:
        diff=res[h][:2048]-z
        scores[h]=dict(C=rel(diff,z-x),E=rel(diff,z-y),high=rel(diff[high],(z-y)[high]))
    for r in ['3','7']:
        for field in ['C','E']:err[field+r]=abs(scores['y'+r][field]-info[field+r])
    interventions={}
    for l in range(4):
        t=np.flatnonzero((idx[:,1]==l)&(idx[:,2]==0))
        ctl=np.flatnonzero((idx[:,1]==l)&(idx[:,2]>0))
        assert len(t)==256 and len(ctl)==512
        gate=res['gate'][t];rand=res['gate'][ctl]
        assert rel(sq(rand)-sq(gate[:64]).repeat(8),sq(rand))<1e-10
        observed=m.run(x[:256],gate=(l,gate))-z[:256]
        randomized=(m.run(x[:64].repeat(8,1),gate=(l,rand))-z[:64].repeat(8,1)).view(8,64,512)
        rec=interventions[str(l+1)]={}
        for order in ['3','7']:
            v=res['y'+order]
            delta=v[t]-v[:256]
            I=rel(delta-observed,observed)
            score=lambda val:float((val*delta[:64]).sum()/(delta[:64]**2).sum())
            controls=[score(a)for a in randomized]
            idx_low=delta.abs().argsort(1)[:,:128]
            frac=float(observed.gather(1,idx_low).square().sum()/observed.square().sum())
            cos=float((observed*delta).sum()/observed.norm()/delta.norm())
            observed_score=score(observed[:64])
            rec[order]=dict(I=I,cos=cos,frac=frac,target=observed_score,random=controls,
                       passes=bool(I<=.1 and cos>.99 and frac<.05 and abs(1-observed_score)<min(abs(1-w)for w in controls)))
            err[f'I{order}_layer{l+1}']=abs(I-info['I'+order][l])
    verify=dict(environment=stamp(),commit=sha(dest/'commit.json'),reference_time=at,tag=tag,k=k,
                  scores=scores,gate=interventions,errors=err)
    save(dest,'score',verify)
    print(tag,k,'max',max(err.values()),'controls',sum(q[h]['passes'] for q in interventions.values()for h in ['3','7']),flush=True)
    assert max(err.values())<1e-9
if __name__=='__main__':
    for tag in sys.argv[2:] or list(design):
        for k in design[tag]['models']:
            dst=Path(sys.argv[1])/'polynomial'/(tag+'_'+k)
            evaluate(dst,tag,k)
