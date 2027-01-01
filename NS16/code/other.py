"""Reproduce even readouts, initialization controls, raw fp32 execution and support exchange."""
from flows import *
def read(p):return json.loads(p.read_text())
def regress(x,t):
    X=x[:4096];Y=t[:4096];mu=X.mean(0);b=Y.mean(0)
    H=X-mu;gram=H.T@H;ridge=gram.diagonal().mean()*1e-8
    W=th.linalg.solve(gram+ridge*th.eye(len(gram),device=dev),H.T@(Y-b))
    pred=(x[4096:]-mu)@W+b
    return rel(pred-t[4096:],t[4096:])
def features(W,b,u,x):
    r=[];n=len(x);q=th.cat((x,-x,x[:1]*0))/u
    for w,l in zip(W[:4],b[:4]):
        q=nn.gelu(q@w+l)
        r.append((q[:n]+q[n:2*n])*.5-q[-1])
    return r
def group(f):
    d=f.desc
    draws=[draw(d['seed'][s],d['split'][s])for s in ['train','val','test']]
    masks=(abs(np.vstack(draws))>0)
    g=np.random.default_rng(1578201200+int(f.tag[1:]))
    eligible=np.flatnonzero(masks[:28000].sum(1)==8)
    info=np.left_shift(1,np.arange(60,dtype=np.int64))
    support=masks.astype(np.int64)@info
    used=set();added=set();rows=[];small=100000
    for _ in range(1000000):
        a,b=g.choice(eligible,2,replace=False)
        if support[a]&support[b] or support[a] in used or support[b]in used:continue
        x=g.permutation(np.flatnonzero(masks[a]));y=g.permutation(np.flatnonzero(masks[b]))
        l=np.r_[x[:4],y[4:]];r=np.r_[y[:4],x[4:]]
        o,p=[info[q].sum()for q in (l,r)]
        if o in added or p in added or np.any((support&o)==o)or np.any((support&p)==p):continue
        for h in (l,r):
            for triple in itertools.combinations(info[h],3):
                value=sum(triple);n=np.count_nonzero(support[:28000]&value==value);small=min(small,int(n))
        used.update([support[a],support[b]]);added.update([o,p]);rows.append([x,y,l,r])
        if len(rows)==64:break
    assert len(rows)==64 and len(added)==len(used)==128
    c=np.zeros((4,64,16,60),np.complex128)
    for i,indices in enumerate(rows):
        a=g.uniform(.25,.75,(16,60))*np.exp(1j*g.uniform(-np.pi,np.pi,(16,60)))
        for j,s in enumerate(indices):c[j,i][:,s]=a[:,s]
    assert np.array_equal(c[0]+c[1],c[2]+c[3])
    return c.reshape(-1,60),small
def compare(m,x,y):
    z=m.run(x);a,b,c,d=z.chunk(4);terms=m.series(x)
    diff=lambda u: (u.chunk(4)[2]-u.chunk(4)[0])+(u.chunk(4)[3]-u.chunk(4)[1])
    g,v0,w=diff(z),diff(x),diff(y)
    r=dict(seen=rel((z-y)[:2048],(y-x)[:2048]),novel=rel((z-y)[2048:],(y-x)[2048:]),interaction=rel(g-w,w-v0))
    for j in [2,3,7]:
        u=diff(sum(terms[:j],m.y0))
        r['E'+str(j)]=rel(u-g,g-w)
    return r
def run(tag):
    expected=read(home/'other_reference.json')[tag]
    f=Fluid(tag);seed=1531020000+f.idx*1000
    c=np.vstack((draw(seed,4096),draw(seed+1,2048)))
    x=f.inputs(c);t=((f.truth(c)+f.truth(-c))*.5)@f.V.T
    shuffled=t.clone()
    shuffled[:4096]=t[T(np.random.default_rng(seed+6).permutation(4096))]
    co,small=group(f)
    assert hashlib.sha256(co.tobytes()).hexdigest()==expected['hash']
    xx=f.inputs(co);yy=f.truth(co)
    test=draw(f.desc['seed']['test'],6000)
    u=f.inputs(test);v=f.truth(test)
    base={'input':regress(x,t),'squares':regress(x*x,t)}
    th.manual_seed(f.desc['seed']['init'])
    toy=[th.nn.Linear(512,512,dtype=th.float32,device='cpu') for _ in range(4)]
    ws=[q.weight.T.to(dev,dtype=th.float64)for q in toy];bs=[th.zeros(512,device=dev)for _ in toy]
    rows={}
    for key in design[tag]['models']:
        m=Map(tag,key)
        h=features(m.W,m.b,m.s,x)
        init=features(ws,bs,m.s,x)
        scores=dict(**base,trained=[regress(a,t)for a in h],untrained=[regress(a,t)for a in init],shuffled=regress(h[-1],shuffled))
        res=compare(m,xx,yy)
        def fp32(z):
            h=(z/m.s).float()
            for i in range(4):h=nn.gelu(h@m.W[i].float()+m.b[i].float())
            return ((h@m.W[-1].float()+m.b[-1].float())*m.s).double()
        a=th.cat([fp32(w) for w in u.split(2048)])
        z=m.run(u)
        precision=dict(P64=rel(z-v,v-u),P32=rel(a-v,v-u),E32=rel(a-z,z-v))
        row=expected[key]
        errs={k:float(np.max(abs(np.asarray(r)-row[k])))for k,r in (scores|res).items()}
        rows[key]=dict(scores=scores,regroup=res,precision=precision,deltas=errs)
        print(tag,key,'readout',scores['trained'][-1],'novel',res['novel'],'delta',max(errs.values()),flush=True)
    return dict(environment=stamp(),minimum=small,models=rows)
if __name__=='__main__':
    th.backends.cudnn.allow_tf32=False
    for tag in sys.argv[2:] or list(design):
        rec=run(tag)
        save(Path(sys.argv[1])/'other',tag,rec)
        assert max(e for r in rec['models'].values() for e in r['deltas'].values())<1e-7
