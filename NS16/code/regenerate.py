"""Recompute the W2–4 search from the input data and frozen parents. CUDA, >= 16 GB recommended.
The 34k by 34k Cholesky matrix is an FP32 preconditioner. All finite maps and checks are FP64.
This independent port uses the historical projected-gradient and finite correction algorithm.
Usage: python regenerate.py NS16_rotations.zip out [S02 ...] after screen.py.
The archive is a source for the J64 parents. Its fitted rotations enter only in the final comparison.
"""
from surgery import *
import gc
def skew(x):return .5*(x-x.transpose(-1,-2))
def flat(y):return y.reshape(len(y),-1)
def peak(y):return float(y.abs().max())
def chol(A):
    info=th.zeros((),device=dev,dtype=th.int32)
    addr=A.data_ptr()
    L,info=th.linalg.cholesky_ex(A,check_errors=False,out=(A,info))
    if info.item() or L.data_ptr()!=addr:raise RuntimeError("unexpected factorization")
    return L
def triangular(L,x):
    a=th.linalg.solve_triangular(L,x.float(),upper=False)
    return th.linalg.solve_triangular(L.T,a,upper=True).double()
def axes(m,f):
    # Numerically construct three orthonormal null frames, independently of the witness files.
    back=(m.W[4]*m.s)@f.V.T
    targets={}
    for j in range(3,-1,-1):
        targets[j]=m.a[j][1][:,None]*back
        back=m.W[j]@targets[j]
    Z=[]
    L=f.V/m.s
    for j in range(4):
        pre=L@m.W[j]
        if j>0:
            a=nn.gelu(m.q[j-1])@m.W[j]
            C=th.cat([targets[j],pre.T,a[:,None]],1)
            U,s,_=th.linalg.svd(C/C.norm(dim=0).clamp_min(1e-45),full_matrices=True)
            z=U[:,C.size(1):].contiguous()
            assert z.size(1)==271 and rel(C.T@z,C)<1e-10
            Z.append(z)
        L=pre*m.a[j][1]
    return th.stack(Z)
class Problem:
    def __init__(self,m,f,x,y):
        self.m=m;self.f=f
        self.Z=axes(m,f)
        self.WZ=[w@z for w,z in zip(m.W[1:4],self.Z)]
        self.X=x;self.Y=y
        self.nt=28000;self.I=th.eye(271,device=dev)
        self.base=th.cat([m.run(chunk)for chunk in x.split(2048)])
        self.er=self.base-y
        self.den=sq(self.er);self.dtrain=self.den[:self.nt].sum()
        self.P=rel(self.er[:self.nt],(y-x)[:self.nt])
        self.B=m.W[4]*m.s
        self.pre=[];self.slope=[];self.orig=[];self.left=[]
        v=x/m.s
        for j in range(4):
            if j:self.left.append(v@self.WZ[j-1])
            z=v@m.W[j]+m.b[j]
            v=nn.gelu(z)
            if j:
                self.pre.append(z)
                self.slope.append(th.special.ndtr(z)+z*th.exp(-.5*z*z)/math.sqrt(2*math.pi))
                self.orig.append(v)
    def prep(self):
        r=self.er@self.B.T
        a=[];b=[];length=[]
        for i in reversed(range(3)):
            r=r*self.slope[i]
            p=self.left[i];q=r@self.Z[i]
            u=sq(p).sqrt();p=p/u[:,None]
            q=q-(p*q).sum(1)[:,None]*p
            v=sq(q).sqrt()
            a.append(p);b.append(q/v[:,None]);length.append(u*v)
            if i:r=r@self.m.W[i+1].T
        lengths=th.stack(length[::-1],1)
        scale=sq(lengths).sqrt()
        self.scale=math.sqrt(2.)*scale/self.den
        self.a=a[::-1]
        self.b=[y*(v/scale)[:,None] for y,v in zip(b[::-1],lengths.T)]
        n=len(self.den)
        th.cuda.empty_cache()
        assert th.cuda.mem_get_info()[0]>8_000_000_000
        gram=th.empty((n,n),device=dev,dtype=th.float32).T
        for i,(ar,br)in enumerate(zip(self.a,self.b)):
            a,b=ar.float(),br.float()
            for start in range(0,n,512):
                z=slice(start,start+512)
                h=(a[z]@a.T)*(b[z]@b.T)
                h.addcmul_(a[z]@b.T,b[z]@a.T,value=-1.)
                if i:gram[z].add_(h)
                else:gram[z].copy_(h)
        if peak(gram.diagonal()-1.)>3e-5:raise RuntimeError("row normalization")
        self.L=chol(gram)
    def forward(self,x):
        if x.ndim==4:return th.stack([self.forward(g)for g in x],1)
        return math.sqrt(2.)*sum(((a@k)*b).sum(1)for a,k,b in zip(self.a,x,self.b))
    def back(self,d):
        if d.ndim==2:return th.stack([self.back(col)for col in d.T])
        return math.sqrt(2.)*skew(th.stack([a.T@(b*d[:,None])for a,b in zip(self.a,self.b)]))
    def right_inverse(self,d,loops=1):
        h=d[:,None] if d.ndim==1 else d
        X=triangular(self.L,h)
        for _ in range(loops):X+=triangular(self.L,h-self.forward(self.back(X)))
        R=self.back(X)
        return R[0] if d.ndim==1 else R
    def form(self,z):
        gram=z.new_zeros((len(z),len(z)))
        for start in range(0,self.nt,2048):
            a=slice(start,min(start+2048,self.nt))
            h=0
            for i in range(3):
                if i:h=h@self.m.W[i+1]
                h=(h+(self.left[i][a]@z[:,i])@self.Z[i].T)*self.slope[i][a]
            M=flat(h@self.B)
            gram.addmm_(M,M.T)
        return gram/self.dtrain
    def gradient(self,x):
        # Cubic surrogate of the sign margins. Rest and the transmitted linear inputs are fixed.
        with th.enable_grad():
            u=th.zeros(3,271,271,device=dev,requires_grad=True)
            p,q,r=x/self.m.s,th.zeros_like(x),th.zeros_like(x)
            for j in range(4):
                w=self.m.W[j] if not j else self.m.W[j]+(self.WZ[j-1]@u[j-1])@self.Z[j-1].T
                a=self.m.a[j]
                g,h,l=p@w,q@w,r@w
                p=a[1]*g;q=a[1]*h+a[2]*g*g
                r=a[1]*l+2*a[2]*g*h+a[3]*g**3
            lin=(p@self.B).detach()
            V=self.f.V
            mul=th.stack((lin,((lin@V.T)*self.f.w)@V),1)
            values=(2*mul*(r@self.B)[:,None,:]).sum(-1)/self.f.metric(x)
            return skew(th.stack([th.autograd.grad(v,u,retain_graph=True)[0]for v in values.ravel()]).detach())
    def propose(self,x,radius):
        e=self.f.ratio(x,self.m.run(x)).flatten()
        g=self.gradient(x)
        projected=g-self.right_inverse(self.forward(g),3)
        norm=flat(projected).norm(dim=1)
        assert peak(self.forward(projected)/norm)<1.e-7
        p=flat(projected)/norm[:,None]
        U=skew(th.linalg.solve(p@p.T,p).view_as(projected))
        M=self.form(U)
        offset=e/norm
        cost=float(th.sqrt(offset@M@offset))
        d=offset if cost<radius else offset*0.
        labels=np.array(list(itertools.product([-1.,1.],repeat=2)))
        words=T(np.stack([np.roll(labels,-j,0)for j in range(4)]))
        s=words.flatten(1)
        H=s@M
        a=(H*s).sum(1);b=H@d
        h=(b+(b*b+a*(radius**2-d@M@d)).sqrt())/a
        initial=skew(((h[:,None]*s-d)@flat(U)).reshape(4,3,271,271))
        return initial,words,cost
    def residual(self,k,radius):
        O=th.stack([th.matrix_exp(z)for z in k])
        d=0.
        for j in range(3):
            h=0. if not j else d@self.m.W[j+1]
            z=self.left[j] if not j else self.left[j]+d@self.WZ[j]
            h=h+(z@(O[j]-self.I))@self.Z[j].T
            d=nn.gelu(self.pre[j]+h)-self.orig[j]
        motion=d@self.B
        e=sq(motion)
        r=(2*(motion*self.er).sum(1)+e)/self.den
        size=(e[:self.nt].sum()/self.dtrain).sqrt()/radius
        return O,r,size
    def solve(self,init,radius):
        k=init.clone();best=None;d=[];h=[];trace=[];score=math.inf
        for i in range(29):
            O,r,z=self.residual(k,radius)
            err=peak(r);cost=max(err/1.e-7,abs(float(z)-1.)/1.e-5)
            if cost<score:best=O;score=cost
            trace.append(err)
            if cost<.06 or z>6 or norm(k)>33 or not math.isfinite(cost):break
            step=-self.right_inverse(r/self.scale)+(1-z)*init
            if norm(step)>55:break
            if i>=14 and score>1000 and min(trace[-5:])>.95*min(trace[:-5]):break
            d.append(step.flatten());h.append((k+step).flatten())
            if len(h)>12:h.pop(0);d.pop(0)
            if len(d)==1:k=k+step;continue
            b=th.stack(d)
            u=b[:-1]-b[-1:];a=u@u.T
            mu=1.e-13*a.diagonal().max().clamp_min(1.e-20)
            v=th.linalg.solve(a+mu*th.eye(len(a),device=dev),-u@b[-1])
            k=skew((h[-1]+v@(th.stack(h[:-1])-h[-1])).view_as(init))
        return best,trace,score

def rebuild(z,w,tag,dest):
    f=Fluid(tag);d=f.desc
    def split(s):
        c=draw(d['seed'][s],d['split'][s])
        return f.inputs(c),f.truth(c)
    a,b=split('train');c,e=split('val')
    X,Y=th.cat([a,c]),th.cat([b,e])
    refs=json.loads((home/'earlier_P.json').read_text())[tag]
    screen=json.loads((Path(dest)/'screen'/(tag+'.json')).read_text())
    assert screen['n']==22
    for k in ['N1L6','N1LE','N1LC','N1GCP','N3FC']:
        name=tag+'_'+k
        data=Path(dest)/'regenerated'/name
        subset=screen['sites'][k]
        if all((data/(mode+'.json')).is_file()for mode in subset):
            assert all(json.loads((data/(mode+'.json')).read_text())['stamp']==stamp()for mode in subset)
            continue
        gc.collect();th.cuda.empty_cache()
        t=time.perf_counter()
        m=fc(z,tag,w['fc'][tag]) if k=='N3FC'else Map(tag,k)
        problem=Problem(m,f,X,Y)
        problem.prep()
        ref=refs['A6' if k=='N1L6' else 'IC']
        src=coeffs(m,f);svals=sv(m)
        print(name,'P',problem.P,'setup',round(time.perf_counter()-t,1),flush=True)
        for mode,ids in subset.items():
            if (data/(mode+'.json')).is_file():
                assert json.loads((data/(mode+'.json')).read_text())['stamp']==stamp()
                continue
            sites=get_sites(f,ids,mode,X)
            radius=.0075 if mode!='abs'else .0075*ref/problem.P
            proposals,words,cost=problem.propose(sites,radius)
            solution=[problem.solve(u,radius) for u in proposals]
            dossier=w['cohorts'][name];cfg=dossier['items'][mode]
            assert (cfg['rows']==ids and cfg['targets']==host(words).tolist()),(name,mode,cfg['targets'],host(words))
            assert abs(radius/cfg['level']-1.)<1e-6,(radius,cfg['level'])
            refZ=T(unpack(z,name+'_axes.npy',dossier['axes']))
            refO=T(unpack(z,name+'_'+mode+'.npy',cfg['sha']))
            before=host(f.ratio(sites,m.run(sites)))
            seed=1531020005+f.idx*1000 if mode in ('chain','abs')else 1635910501+1000*int(tag[1:])
            extra=f.inputs(draw(seed,192));base=m.run(extra)
            record=[]
            for word,(O,trace,score)in enumerate(solution):
                r=copy_with_rotations(m,problem.Z,O)
                old=copy_with_rotations(m,refZ,refO[word])
                def wdiff(u,v):return th.stack([a-b for a,b in zip(u.W[1:4],v.W[1:4])])
                gap=rel(wdiff(r,old),wdiff(old,m))
                certificate=cert(m,r,f,src,svals,O)
                rec=test(m,r,f,X,Y,problem.base,problem.den,sites,base,before,extra,dict(cfg,level=radius),word,certificate)
                rec.update(trace=trace,score=score,weight_gap=gap)
                record.append(rec)
            save(data,mode,dict(stamp=stamp(),tag=tag,parent=k,mode=mode,rows=ids,
                level=radius,budget_diff=radius/cfg['level']-1.,cost=cost,records=record))
            print(name,mode,'success',sum(t['success']for t in record),'agree',sum(t['status_agrees']for t in record),
                  'max loss',max(max(t['hi']) for t in record),'wdiff',max(t['weight_gap']for t in record),
                  'sec',round(time.perf_counter()-t,1),flush=True)
        del problem,m
if __name__=='__main__':
    if not str(dev).startswith('cuda'):raise SystemExit('CUDA required for this search.')
    with zipfile.ZipFile(sys.argv[1])as z:
        w=json.loads(z.read('witnesses.json'))
        for tag in sys.argv[3:] or list(design):rebuild(z,w,tag,sys.argv[2])
