"""Mixed wave responses, suppression and fixed masks. All coordinates derived from the frozen weights."""
from flows import *
def read(p):return json.loads(p.read_text())
def idx2(rows):
    off=np.array([[0,0],[0,60],[60,0],[60,60]])
    return T((rows[:,None,:]+off[None,:,:]).reshape(-1,2).T)
def amplitude(n,d,r):return r.uniform(.25,.75,(n,d))*np.exp(1j*r.uniform(-np.pi,np.pi,(n,d)))
class Cuts:
    def __init__(self,f,m):
        self.m=m;self.f=f
        self.layers=[]
        J=f.V/m.s
        for w,a in zip(m.W,m.a):
            U=J@w
            D=th.linalg.pinv(U,rtol=1e-12)
            assert float((U@D-th.eye(120,device=dev)).abs().max())<1e-8
            self.layers.append((U,D))
            J=U*a[1]
    def interaction(self,sel,rank=False):
        # Terminal mixed derivative, a row per quadrature pair. Input coordinates are
        # velocity-orthonormal unless ranking, which uses unit vorticity amplitudes.
        i,k=idx2(sel)
        output=0.
        for j,(U,D)in enumerate(self.layers):
            a=self.m.a[j]
            generated=(2*a[2])*(U[i]*U[k])
            output=(output@self.m.W[j])*a[1]+generated if j else generated
        Y=output@self.m.W[4]*self.m.s
        return Y*(self.f.amp[i]*self.f.amp[k])[:,None] if rank else Y
    def ranked(self):
        v=host(sq(self.interaction(ij,True)).reshape(-1,4).sum(1).sqrt())
        return np.argsort(v,kind='stable')[:326],v
    def filter(self,x,sel,lengths=None):
        i,k=idx2(sel)
        m=self.m;h=x/m.s;norms=[]
        for j,(U,D)in enumerate(self.layers):
            p=h@m.W[j]+m.b[j]
            t=(p-m.q[j])@D
            d=(t[:,i]*t[:,k])@((U[i]*U[k])*(2*m.a[j][2]))
            mag=sq(d).sqrt()
            if lengths is not None:d=d*(lengths[j]/mag.clamp_min(1e-30))[:,None]
            norms.append(mag)
            h=nn.gelu(p)-d
        return (h@m.W[4]+m.b[4])*m.s,norms
    def terminal(self,x,y,sel):
        i,k=idx2(sel)
        q=x@self.f.V.T
        return y-(q[:,i]*q[:,k])@self.interaction(sel)
    @staticmethod
    def parts(z,U,D,rows):
        b=(z@D).gather(1,rows)
        def pair(i):return b[:,i:i+1]*U[rows[:,i]]+b[:,i+1:i+2]*U[rows[:,i+1]]
        return pair(0),pair(2)
    def factor(self,x,rows):
        m=self.m;h=x/m.s;native=[]
        for j,(U,D)in enumerate(self.layers):
            p=h@m.W[j]+m.b[j]
            a,b=self.parts(p-m.q[j],U,D,rows)
            h=nn.gelu(p-a)+nn.gelu(p-b)-nn.gelu(p-a-b)
            native.append(h-nn.gelu(p))
        return (h@m.W[4]+m.b[4])*m.s,native
    def poly(self,x,rows):
        # Independent polynomial of the actual edited map, computed by inclusion-exclusion
        # on local Taylor terms. The first-order coefficient is unchanged in all layers.
        m=self.m;one=x/m.s;two=three=th.zeros_like(one)
        for j,(U,D)in enumerate(self.layers):
            c=m.a[j]
            u,v,w=(a@m.W[j] for a in (one,two,three))
            a,b=self.parts(u,U,D,rows);p,q=self.parts(v,U,D,rows)
            one=u*c[1]
            two=c[1]*v+c[2]*((u-a)**2+(u-b)**2-(u-a-b)**2)
            uv=(u-a)*(v-p)+(u-b)*(v-q)-(u-a-b)*(v-p-q)
            three=c[1]*w+2*c[2]*uv+c[3]*((u-a)**3+(u-b)**3-(u-a-b)**3)
        raw=m.series(x,deg=3)
        d2=(two@m.W[4])*m.s-raw[1]
        return d2,d2+(three@m.W[4])*m.s-raw[2]
def onmask(f,C,x,y,tag,k,coeff):
    M=C.m
    sel,v=C.ranked()
    inactive=zeros_of_physics();assert inactive.sum()==326
    parent=M.run(x)
    weak=C.filter(x,ij[sel])[0]
    oracle,lengths=C.filter(x,ij[inactive])
    def P(z):return rel(z-y,y-x)
    ctrl=[];audit=[];common=np.ones(len(x),bool);tests=[]
    with np.load(home/'control_reference.npz',allow_pickle=False)as fid:arch=fid[tag+'_'+k]
    present=abs(coeff)>0
    supports=present[:,ij[:,0]]&present[:,ij[:,1]]
    for j in range(8):
        rng=np.random.default_rng(1746840000+int(tag[1:])*10+j)
        mask=rng.choice(np.flatnonzero(~inactive),326,replace=False)
        control=C.filter(x,ij[mask],lengths)[0]
        ctrl.append(P(control))
        valid=supports[:,mask].any(1)
        common &= valid
        err=host(sq(control-y));tests.append(err)
        denominator=host(sq(y-x))
        def scores(g):
            return [float(np.sqrt(a[g].sum()/denominator[g].sum()))for a in (err,arch[:,4+j])]
        audit.append(dict(unsupported=int((~valid).sum()),comparable=scores(valid),all=scores(slice(None)),
                          no_pair=scores(~valid) if (~valid).any()else None,
                          err_diff_count=int((abs(err-arch[:,4+j])>1.e-10).sum()),
                          err_diff_supported=int((abs(err[valid]-arch[valid,4+j])>1.e-10).sum()),
                          max_supported=float(abs(err[valid]-arch[valid,4+j]).max())))
    panel=np.column_stack([denominator]+[host(sq(qq-y)) for qq in [parent,weak,oracle]]+tests)
    def table(block):
        z=block[common].sum(0)
        return (z[1:]/z[0])**.5
    fair=table(panel);old=table(arch)
    stable=dict(n=int(common.sum()),P=fair.tolist(),old=old.tolist(),delta=float(abs(fair-old).max()))
    flags=[host((f.metric(z)>f.metric(x)).sum(0)).tolist()for z in (parent,weak,oracle,y)]
    below=v[inactive,None]-v[None,~inactive]
    return dict(P=P(parent),weak=P(weak),phys=P(oracle),overlap=int(inactive[sel].sum()),ctrl=ctrl,counts=flags,
                better=int((sq(weak-y)<sq(parent-y)).sum()),roc=float((below<0).mean()+.5*(below==0).mean()),
                reduction=1-P(weak)/P(parent),ranks=sel.tolist(),strengths=v.tolist(),control_check=audit,supported=stable)
ids=[list(map(tuple,wave)).index(x)for x in [(1,1),(2,-1),(1,-1),(2,1)]]
pair_axes=np.ravel([[i,i+60] for i in ids])
def triad(f,C):
    m=C.m
    terms=np.zeros((3,60),complex)
    terms[0,ids[:2]]=.5;terms[1,ids[2:]]=-.5;terms[2]=terms[0]+terms[1]
    x=f.inputs(terms);y=f.truth(terms);parent=m.run(x)
    k=list(map(tuple,wave)).index((3,0))
    def rate(z):return host((z-x)@f.V[k]/(f.amp[k]*.01)).tolist()
    rec=dict(solver=rate(y),raw=rate(parent))
    for j,key in enumerate(['A','B']):
        a,b=ids[2*j:2*j+2];others=[i for i in range(60)if i not in(a,b)]
        r=np.random.default_rng(1614280000+100*int(f.tag[1:])+j)
        c=amplitude(8,60,r)
        tests=[]
        for pair in [(k,l)for k in (a,b)for l in others]+[(a,b)]:
            q=np.zeros_like(c);q[:,pair]=c[:,pair];tests.append(q)
        data=f.inputs(np.vstack(tests))
        selection=T(np.tile(pair_axes[4*j:4*(j+1)],(len(data),1)))
        def leak(z):
            n=sq(z-m.run(data)).reshape(117,8).sum(1).sqrt()
            return float(n[:-1].max()/n[-1])
        # Comparison with a fixed linear projection *after* nonlinear mixing.
        h=data/m.s
        z1,z2=np.triu_indices(8);keep=(z1//2==2*j)&(z2//2==2*j+1)
        for l,(U,D)in enumerate(C.layers):
            p=h@m.W[l]+m.b[l];q=m.q[l]
            B=U[pair_axes]
            R=B[z1]*B[z2]*m.a[l][2]
            R=R/sq(R).sqrt()[:,None]
            A=th.linalg.pinv(R,rtol=1e-13)
            h=nn.gelu(p)-(nn.gelu(p)-nn.gelu(q)-(p-q)*m.a[l][1])@A[:,keep]@R[keep]
        rec[key]=dict(rate=rate(C.factor(x,selection[:3])[0]),
                      pre=leak(C.factor(data,selection)[0]),post=leak((h@m.W[4]+m.b[4])*m.s))
    return rec
def backgrounds(f):
    a,b=np.repeat(ij,4,axis=0).T;n=len(a);row=np.arange(n)
    r=np.random.default_rng(1701930000+int(f.tag[1:]))
    c=amplitude(n,60,r)
    s=r.random((n,60));s[row,a]=3.;s[row,b]=3.
    v=c*(s.argsort(1).argsort(1)<r.integers(8,23,(n,1)))
    p=v.copy();q=v.copy();p[row,a]=c[row,a];q[row,b]=c[row,b]
    d=p.copy();d[row,b]=c[row,b]
    z=np.vstack([v,p,q,d])
    return T(np.stack([a,a+60,b,b+60],1)),f.inputs(z),f.truth(z)
def allpairs(f,C,rows,x,y):
    def contrast(z):
        a,b,c,d=z.chunk(4)
        return d-b-c+a
    X=x[-len(rows):]
    z=C.m.run(x);y0=z[-len(rows):]
    D=contrast(z);G=contrast(y)
    d2,d3=C.poly(X,rows)
    value,native=C.factor(X,rows)
    d=value-y0
    per=sq(d+D).view(-1,4).sum(1)/sq(D).view(-1,4).sum(1)
    controls=[]
    for k in range(8):
        r=np.random.default_rng(1733110000+10*int(f.tag[1:])+k)
        h=X/C.m.s
        for j,v in enumerate(native):
            w=v[:,r.permutation(512)]*T(r.choice([-1.,1.],(1,512)))
            h=nn.gelu(h@C.m.W[j]+C.m.b[j])+w
        controls.append(rel((h@C.m.W[4]+C.m.b[4])*C.m.s-y0+D,D))
    quiet=T(np.repeat(zeros_of_physics(),4))
    def metrics(i):
        return dict(F=rel((d+D)[i],D[i]),Y=rel((d+G)[i],G[i]),I2=rel((d2-d)[i],d[i]),I3=rel((d3-d)[i],d[i]),
                    signal=rel(D[i],D))
    return dict(all=metrics(slice(None)),quiet=metrics(quiet),active=metrics(~quiet),over=int((per>.01).sum()),
                controls=controls,pair=host(per.sqrt()).tolist())
def case(tag):
    f=Fluid(tag);u=draw(1746810000+int(tag[1:]),4096);x=f.inputs(u);y=f.truth(u)
    grid=backgrounds(f);ans={}
    expected=read(home/'wave_reference.json')[tag]
    for k in design[tag]['models']:
        cut=Cuts(f,Map(tag,k))
        v=onmask(f,cut,x,y,tag,k,u)
        tri=triad(f,cut);allp=allpairs(f,cut,*grid)
        ans[k]=dict(mask=v,triad=tri,interactions=allp)
        chk=expected[k]
        def err(q,r):return float(np.max(abs(np.array(q)-np.array(r))))
        d=[err(q,r) for h,r in chk['weak'].items() if h!='ctrl' for q in [v[h]]]
        d.append(v['supported']['delta'])
        ans[k]['full_random_drift']=err(v['ctrl'],chk['weak']['ctrl'])
        ans[k]['supported_random_drift']=max(abs(a['comparable'][0]-a['comparable'][1]) for a in v['control_check'])
        d.extend(err(tri[a][h],value)for a in ('A','B')for h,value in chk[a].items())
        d.extend(err(allp['all'][h],value)for h,value in chk['all'].items())
        d.extend([err(allp['controls'],chk['ctrl']),err(allp['over'],chk['over'])])
        ans[k]['diff']=max(d)
        print(tag,k,'delta',max(d),'overlap',v['overlap'],'P reduction',v['reduction'],'pair error',allp['all'],flush=True)
    return dict(rows=ans,identity=stamp())
if __name__=='__main__':
    for tag in sys.argv[2:] or list(design):
        v=case(tag)
        save(Path(sys.argv[1])/'waves',tag,v)
        assert max(r['diff']for r in v['rows'].values())<1e-8
