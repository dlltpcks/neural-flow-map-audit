"""Replay the two auxiliary procedures. G starts from initialization. FC starts from the matched J tensors.
python auxfit.py gradient RESULT [S02 S03 S04]
python auxfit.py continuation RESULT NS16_rotations.zip [S02 S03 S04]
Uses the archived update primitives plus an independent harness. Logs, no saved tensors, are emitted.
"""
import training as base
from training import *
import torch.nn.functional as F
import gc,io,zipfile
def host(t):return t.detach().cpu().numpy()
def idhash(t):return arr(host(t))
def derive(g0,rms=.006,p=.5,cut=1e-7):
 O,v,S=torch.linalg.svd(g0.detach().double(),full_matrices=False)
 assert v[0]>0
 mask=v>=cut*v[0]
 # s_i dimensionless; hyperparameter sets only an initial RMS convention.
 s=(v[mask]/v[0])**p
 s=(rms*math.sqrt(S.shape[1]))*(s/s.norm())
 r=len(s)
 mat=S[mask]*s[:,None]
 return mat,dict(n=r,cut=cut,received=idhash(g0.double()),sv=host(v).tolist(),frame=idhash(mat))
def analytic(h,S,ctr):
 y=torch.zeros_like(S[0])
 e=y*0.
 C=S
 for j in (0,2,4,6):
  A=h[j].weight.T.double()
  b=h[j].bias.double()
  z=y@A+b
  F1=.5*torch.erfc((-1./math.sqrt(2))*z)
  D=torch.exp(-.5*z.square())/math.sqrt(2*math.pi)
  s=F1+z*D
  T=C@A
  if ctr:e=(e@A)*s+D*(1.-.5*z.square())*T.square().sum(0)
  C=T*s
  y=z*F1
 return y+ctr*e,C
class Optim:
 def __init__(self,model,grad0,p,sig,ctr,lrh,lrB,lra,eps=1e-12):
  # The optimizer gets no training tensors and requires no second forward on training inputs.
  self.S,self.span=derive(grad0,sig,p)
  self.h=copy.deepcopy(model[:-1]).requires_grad_(True)
  self.center=ctr
  with torch.no_grad():
   y,C=analytic(self.h,self.S,ctr)
   W=model[-1].weight.T.double().detach()
   b=model[-1].bias.double().detach()
   self.U=C@W
   self.B=W.clone().contiguous();self.a=b+y@W
  self.o=[self.B,self.U,self.a]
  for a in self.o:a.requires_grad_(True)
  ps=[dict(params=tuple(self.h.parameters()),lr=lrh,base=lrh),dict(params=[self.B],lr=lrB,base=lrB),dict(params=[self.U,self.a],lr=lra,base=lra)]
  self.opt=torch.optim.AdamW(ps,lr=lrh,eps=eps,betas=(.9,.999),weight_decay=0.,fused=True)
  self.val=self.emit()
  self.start=max(norm(p-q)/max(1.,norm(p))for p,q in zip(model.parameters(),self.val))
  assert self.start<1.e-9,self.start
 def emit(self):
  mu,C=analytic(self.h,self.S,self.center)
  W=self.B+C.T@torch.linalg.solve(C@C.T,self.U-C@self.B)
  b=self.a-mu@W
  self.C=C.detach()
  return list(self.h.parameters())+[W.T,b]
 @torch.no_grad()
 def send(self,m):
  for p,z in zip(m.parameters(),self.val):p.copy_(z)
 def reverse(self,grads):
  torch.autograd.backward(self.val,[a.to(q.dtype)for a,q in zip(grads,self.val)])
 def update(self,grads,pct,warm):
  self.opt.zero_grad(set_to_none=True)
  self.reverse(grads)
  for j,d in enumerate(self.opt.param_groups):
   base=.003+.997*.5*(1+math.cos(math.pi*pct))
   if j==2:base=.0001+.9999*.5*(1.+math.cos(math.pi*min(1.,pct*2.)))
   d['lr']=d['base']*base*(min(1.,.015+pct*90.) if warm else 1.)
  self.opt.step()
  self.val=self.emit()
def sanity(obj,m,x,y):
 # Verify pullback in float64 at a non-zero displacement from initialization.
 o=copy.deepcopy(m).double().requires_grad_(True); obj.send(o)
 def cost(q):return (q-y).square().sum()/y.square().sum()
 cost(o(x)).backward()
 params=list(obj.h.parameters())+obj.o
 a=obj.emit();args=[u.grad.detach().to(v.dtype)for u,v in zip(o.parameters(),a)]
 da=torch.autograd.grad(a,params,grad_outputs=args)
 q=obj.emit()
 inp=x
 for i in range(5):
  inp=F.linear(inp,q[2*i].double(),q[2*i+1].double())
  if i<4:inp=F.gelu(inp)
 db=torch.autograd.grad(cost(inp),params)
 errors=[norm(v-h)/max(norm(h),1.e-19)for v,h in zip(da,db)]
 assert max(errors)<.00003,errors
 return errors
def slopeT(q):
 return .5*torch.erfc(-q*math.sqrt(.5))+q*torch.exp(-q.square()*.5)/math.sqrt(2*math.pi)
@torch.no_grad()
def direct(m,x,y):
 # Explicit gradients of .5 * sum ||f(x)-y||^2 without resampling or any predictor call.
 z=x;T=[];D=[]
 for j in range(4):
  T.append(z)
  a=m[2*j](z);D.append(slopeT(a));z=F.gelu(a)
 e=m[-1](z)-y
 del a
 base=float(e.square().sum())
 G=[];r=e
 for j in range(3,-1,-1):
  r=(r@m[2*j+2].weight)*D[j]
  G.append([r.T@T[j],r.sum(0)])
 G.reverse()
 v=0.
 g2=0.
 for j,(w,b)in enumerate(G):
  r=T[j]@w.T+b
  if j:r+=v@m[2*j].weight.T
  v=r*D[j]
  g2+=w.square().sum()+b.square().sum()
 v=v@m[-1].weight.T
 step=.20*g2/v.square().sum()
 graderr=abs(float((v*e).sum()/g2)-1.)
 assert graderr<1.e-5,graderr
 mu=z.mean(0);A=z-mu
 C=A.T@A
 sp=torch.linalg.eigvalsh(C)
 lam=torch.maximum(sp[0],sp[-1]*1.e-12)
 C.diagonal().add_(lam)
 delta=torch.cholesky_solve(A.T@e,torch.linalg.cholesky(C))*.30
 beta=.30*e.mean(0)-mu@delta
 approx=step*v+z@delta+beta
 forecast=float((e-approx).square().sum())/base
 assert forecast<=1.0000001
 moves=[step*g for a in G for g in a]+[delta.T,beta]
 sizes=[float(p.norm())for p in moves]
 assert all(t>0 and math.isfinite(t)for t in sizes)
 # First mutation happens here after computing all ten directions.
 for p,change in zip(m.parameters(),moves,strict=True):p.sub_(change)
 return dict(L=base,lr=float(step),ridge=float(lam),smin=float(sp[0]),smax=float(sp[-1]),norms=sizes,check=graderr,expect=forecast)

def train_aux(tag,row,tab,X,Y,v,w):
    m0=network(row['seed']['init'],width=512).cuda()
    raw=copy.deepcopy(m0).requires_grad_(True).double()
    dn=Y.square().sum()
    g0=torch.zeros_like(raw[0].weight)
    for xx,yy in zip(X.split(1400),Y.split(1400)):
        e=.5*(raw(xx)-yy).square().sum()/dn
        g0+=torch.autograd.grad(e,raw[0].weight)[0]
    del raw,e,xx,yy
    torch.cuda.empty_cache()
    x,y=X.float(),Y.float()
    den=y.square().sum()
    best=None;out={}
    for stage in ('GC1','GCE','GCP'):
        start=time.perf_counter()
        entry=tab[stage];cfg=entry['config'];steps=cfg['steps']
        m=m0 if best is None else copy.deepcopy(best[2])
        m.requires_grad_(True).train()
        if stage!='GC1':m[:-1].float();m[-1].double()
        solver=Optim(m,g0,*[cfg[k]for k in ('p','sig','ctr','lr','lb','la')])
        assert all(solver.span[k]==v0 for k,v0 in cfg['span'].items()),(tag,stage,solver.span['received'],solver.span['frame'])
        m.float()
        errors=sanity(solver,m,X[:80],Y[:80])
        print('frame',tag,stage,'ok, rank',solver.span['n'],'max pullback error',max(errors),flush=True)
        report=copy.deepcopy(m).double().requires_grad_(False)
        marks={0,1,3,5,10,25,50,100,200,300,400,500,750,1000,1500,*[steps*j//120 for j in range(1,121)]}
        if stage=='GC1':marks={0,1,3,5,10,25,50,100,200,300,400,500,750,1000,1500,*[steps*j//50 for j in range(1,51)],*range(1700,4600,40)}
        readings=[];best=None
        for i in range(steps+1):
            if i%100==0:guard()
            solver.send(m)
            if i in marks:
                solver.send(report)
                a=assess(report,v,w)
                readings.append([i,a])
                if best is None or a<best[0]:best=(a,i,copy.deepcopy(report))
                if strict and len(readings)<6:assert readings[-1]==entry['curve'][len(readings)-1],(i,a,entry['curve'][len(readings)-1])
                if i in (0,1,10,steps)or len(readings)%12==0:
                    print(tag,stage,i,'val',a,'seconds',round(time.perf_counter()-start,1),flush=True)
            if i==steps:break
            if i in (100,1500):sanity(solver,m,X[:80],Y[:80])
            m.zero_grad(set_to_none=True)
            r=m(x)
            ((r-y).square().sum()/den).backward()
            solver.update([q.grad.detach()for q in m.parameters()],i/max(steps-1,1),stage!='GC1')
        out[stage]=summarize(readings,entry)
        out[stage]['gradient_SVD']=cfg['span'];out[stage]['adjoint']=errors
        record(tag+'_'+stage,out[stage]);print('best',stage,best[:2],'max drift',out[stage]['max_abs'],flush=True)
        del solver,m,report,r
    k=read('design.json')[tag]['models']['N1GCP'];p=root/k['file']
    assert sha(p)==k['sha256']
    with np.load(p,allow_pickle=False)as h:gap=compare(h,best[2])
    return gap
def summarize(rows,entry):
    ref=entry['curve'];assert [i for i,x in rows]==[i for i,x in ref]
    drift=[abs(x-y) for (_,x),(_,y)in zip(rows,ref)]
    if strict:assert max(drift)==0,(max(drift),drift[:4])
    return dict(n=len(rows),identical=drift.count(0.),max_abs=max(drift),best=min(rows,key=lambda q:q[1]),curve=rows)
def compare(h,m):
    dif=[];dig={}
    for i in range(5):
        for k,t in [('w',m[2*i].weight.T),('b',m[2*i].bias)]:
            key=k+str(i); a=t.detach().cpu().numpy();dig[key]=arr(a)
            dif.append(float(np.max(np.abs(h[key]-a))))
    return dict(exact=dif.count(0.),max_abs=max(dif),digests=dig)
def continuation(tag,row,tab,x,y,v,w):
    k=read('design.json')[tag]['models']['N1LE'];p=root/k['file']
    assert sha(p)==k['sha256']
    m=network(row['seed']['init'],width=512).cuda().double().requires_grad_(False)
    with np.load(p,allow_pickle=False)as h:
        for j in range(5):
            m[2*j].weight.copy_(torch.as_tensor(h['w'+str(j)].T))
            m[2*j].bias.copy_(torch.as_tensor(h['b'+str(j)]))
    rows=[];checks=[]
    for i in range(65):
        guard()
        if i in (0,1,4,8,16,32,48,64):
            a=assess(m,v,w)
            print(tag,'FC',i,a,flush=True);rows.append([i,a])
        if i<64:checks.append(direct(m,x,y)['check'])
    with zipfile.ZipFile(sys.argv[3])as z:
        info=json.loads(z.read('witnesses.json'))['fc'][tag]
        f=z.read(tag+'_N3FC.npz');assert hashlib.sha256(f).hexdigest()==info['sha256']
        with np.load(io.BytesIO(f),allow_pickle=False)as h:gap=compare(h,m)
    q=summarize(rows,tab['FC']);q['max_gradient_error']=max(checks)
    record(tag+'_FC',q)
    return gap
if __name__=='__main__':
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(2)
    assert sys.argv[1]in ('gradient','continuation')
    strict=base.strict=os.environ.get('NS_STRICT','1')=='1'
    dest=base.dest=Path(sys.argv[2])/sys.argv[1]
    dest.mkdir(parents=True,exist_ok=True)
    solo=(sys.argv[1]=='gradient')
    for tag in sys.argv[(3 if solo else 4):] or ['S02','S03','S04']:
        assert not list(dest.glob(tag+'_*')),'use new output folder'
        row=read('train_reference.json')[tag];tab=read('gradient_reference.json')[tag]
        unit=row['data']['train']['rms']/.006
        (x,y),tr=tensors(tag,row,'train');(v,w),va=tensors(tag,row,'val')
        dif=(train_aux if solo else continuation)(tag,row,tab,x/unit,y/unit,v/unit,w/unit)
        print(tag,'parameters',dif['exact'],'of 10 max',dif['max_abs'],flush=True)
        record(tag+'_done',dict(driver=sha(Path(__file__)),results=dif,train=tr,val=va))
        if strict:assert dif['exact']==10
        del x,y,v,w
        gc.collect();torch.cuda.empty_cache()
