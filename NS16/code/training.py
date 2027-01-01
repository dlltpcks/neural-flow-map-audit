"""Same-seed training replication. Self-contained port of the archived deterministic training primitives.
Runs on a CUDA GPU (the archived calculation used an RTX 3090). No model files enter optimization.
A reproduction run produces only its own logs and result records. It never updates stored weights.
"""
from pathlib import Path
import math,sys,os,time,hashlib,copy,json,shutil
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch,numpy as np
from torch import nn
root=Path(__file__).resolve().parent
def read(n):return json.loads((root/n).read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def arr(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def norm(v):return float(v.norm())
@torch.no_grad()
def fwd(net,x):return torch.cat([net(t) for t in x.split(2048)])
def record(name,obj):
    with (dest/(name+'.json')).open('x') as w:json.dump(obj,w,indent=1,allow_nan=False)
def guard():
    if (dest/'STOP').exists():raise RuntimeError('manual halt')
    if shutil.disk_usage(dest).free<1_130_000_000:raise RuntimeError('insufficient reserve')
    if time.time()>float(os.getenv('NS_UNTIL','inf')):raise RuntimeError('runtime limit reached')
pairs=[(a,b) for a in range(6) for b in range(-5,6) if a>0 or b>0]
def mk(c,n=16):
    w=np.zeros((len(c),n,n),complex)
    p,q=np.asarray(pairs).T
    w[:,p,q]=c;w[:,-p,-q]=c.conj()
    return w
class Sim:
    def __init__(self,device='cuda',size=16,K=5,sub=8,nu=.01):
        self.size=size;self.K=K;self.dev=device;self.sub=sub
        a=torch.fft.fftfreq(size,d=1/size,device=device,dtype=torch.float64)
        self.kx,self.ky=x,y=torch.meshgrid(a,a,indexing='ij')
        self.k2=t=x.square()+y.square()
        self.active=(torch.maximum(abs(x),abs(y))<=K)&(t!=0)
        self.mult=torch.stack([1j*y/t.clamp_min(1),-1j*x/t.clamp_min(1),1j*x,1j*y])
        self.damp=-nu*t
        self.h=.01/sub
        assert size>3*K
    def spatial(self,z):
        return torch.fft.ifft2(z,norm='forward').real
    def v(self,w):
        return self.spatial(w[:,None]*self.mult[:2]).permute(0,2,3,1).reshape(len(w),-1)
    def g(self,w):
        u,v,p,q=self.spatial(w[:,None]*self.mult).unbind(1)
        return (self.damp*w-torch.fft.fft2(u*p+v*q,norm='forward'))*self.active
    def step(self,w):
        h=self.h
        for i in range(self.sub):
            a=self.g(w);b=self.g(w+h*.5*a);c=self.g(w+h*.5*b);d=self.g(w+h*c)
            w=w+(h/6)*(a+2*b+2*c+d)
        return w
def draw(tag,seed,n):
    rng=np.random.default_rng(seed)
    if tag[0]=='S':
        number=rng.integers(8,25,n)
        mask=rng.random((n,60)).argsort(1).argsort(1)<number[:,None]
        coeff=mask*rng.uniform(.25,.75,(n,60))*np.exp(1j*rng.uniform(-np.pi,np.pi,(n,60)))
    else:
        assert tag[0]=='G'
        sd=np.sqrt(((.25**2+.25*.75+.75**2)/3)*(16/60)/2)
        coeff=sd*(rng.standard_normal((n,60))+1j*rng.standard_normal((n,60)))
    return coeff

def network(seed=509,width=1024):
    torch.manual_seed(seed)
    dims=[512]+[width]*4+[512]
    layers=[]
    for a,b in zip(dims,dims[1:]):
        l=nn.Linear(a,b)
        nn.init.zeros_(l.bias)
        layers += [l,nn.GELU()]
    return nn.Sequential(*layers[:-1])

@torch.no_grad()
def regress(h,y,ridge=0.):
    # Fit the last affine layer, including intercept, in float64.
    h=h.double();y=y.double()
    mu=h.mean(0); my=y.mean(0)
    z=h-mu
    g=z.T@z
    if ridge:g.diagonal().add_(ridge)
    q=z.T@(y-my)
    L,info=torch.linalg.cholesky_ex(g)
    if int(info)!=0:raise ArithmeticError('nonpositive Gram')
    W=torch.cholesky_solve(q,L)
    b=my-mu@W
    return W,b

@torch.no_grad()
def directions(x):
 X=x-x.mean(0)
 d,R=torch.linalg.eigh(X.T@X/len(X))
 use=d>d.max()*1.e-10
 S=(X@R[:,use])/d[use].sqrt()
 assert norm(S.T@S/len(S)-torch.eye(S.size(1),device=S.device))<1.e-10
 assert norm(S.mean(0))<1.e-10
 return S.contiguous()
def fold(H,S,U,B,a):
 mu=H.mean(0)
 C=(S.T@(H-mu))/len(H)
 # The (small) matrix inversion uses no labels.
 C=C.double()
 W=B.double()+C.T@torch.linalg.solve(C@C.T,U.double()-C@B.double())
 return W,a.double()-mu.double()@W,mu,C

def tensors(tag,row,split):
    ref=row['data'][split]
    C=draw('S',row['seed'][split],ref['n'])
    sim=Sim(nu=.0025);x=[];y=[]
    for j in range(0,len(C),448):
        z=torch.as_tensor(mk(C[j:j+448]),device='cuda')
        x.append(sim.v(z));y.append(sim.v(sim.step(z)))
    x=torch.cat(x);y=torch.cat(y)
    hashes=[arr(C),arr(x.cpu().numpy()),arr(y.cpu().numpy())]
    ok=hashes==[ref[k]for k in ('coeff','x','y')]
    print('data',tag,split,'exact',ok,flush=True)
    if strict:assert ok,(hashes,ref)
    o=np.random.default_rng(row['order']).permutation(256)
    idx=(2*o[:,None]+np.arange(2)).reshape(-1)
    return (x[:,idx].contiguous(),y[:,idx].contiguous()),dict(digests=hashes,exact=ok)
def check_frequency(j,n,stage):
    other=(1500<=j<=4300 and j%40==0) if stage in ('L6','IC') else j%(120 if stage=='LC' else 160)==0
    return j in (0,1,3,5,10,20,40,80,100,150,1500,n) or j%(n//30)==0 or other
@torch.no_grad()
def assess(m,x,y):
    z=fwd(copy.deepcopy(m).double().requires_grad_(False),x)
    return norm(z-y)/norm(y-x)
@torch.no_grad()
def output_fit(head,h,x,y):
    W,b=regress(fwd(copy.deepcopy(h).double().requires_grad_(False),x),y)
    head.weight.copy_(W.T);head.bias.copy_(b)
def train(tag,stage,row,D,previous=None,goal=None,offset=0):
    start=time.perf_counter()
    cfg=row['stages'][stage]
    epochs=cfg['steps']
    if previous is None:
        m=network(row['seed']['init'],width=512).cuda()
    else:
        m=copy.deepcopy(previous).train().requires_grad_(True)
        m[:-1].float()
    h=m[:-1]
    head=m[-1].double().requires_grad_(False)
    x,y,v,w=D
    X=x.float()
    alt=stage=='L6'
    if alt:
        opt=torch.optim.Adam(h.parameters(),lr=cfg['eta'],eps=1e-12,foreach=False)
        den=y.square().sum()
    else:
        Y=y.float();S=directions(x)
        with torch.no_grad():
            H=fwd(h,X).double();mu=H.mean(0);C=S.T@(H-mu)/len(H)
            W=head.weight.T.detach().clone()
            U=(C@W).clone()
            B=W.clone()
            a=(mu@W+head.bias).clone()
            for z in (U,B,a):z.requires_grad_(True)
        params=[dict(params=ps,lr=alpha,base=alpha)for ps,alpha in
                [(tuple(h.parameters()),cfg['lh']),([B],cfg['lb']),([U,a],cfg['la'])]]
        opt=torch.optim.AdamW(params,lr=cfg['lh'],betas=(.9,.999),weight_decay=cfg['wd'],eps=cfg['eps'],foreach=False)
        T=S.float();den=Y.square().sum()
    best=None;match=None
    observations=[]
    for j in range(epochs+1):
        if j%100==0:guard()
        opt.zero_grad(set_to_none=True)
        H=h(X)
        if alt:
            W,b=regress(H,y)
            r=H.double()@W+b-y
            loss=r.square().sum()/den
        else:
            W,b,mu,C=fold(H,T,U,B,a)
            r=(H-mu)@W.float()+a.float()-Y
            loss=r.square().sum()/den
        if check_frequency(j,epochs,stage):
            with torch.no_grad():
                if alt:output_fit(head,h,x,y)
                else:head.weight.copy_(W.T);head.bias.copy_(b)
                val=assess(m,v,w)
                assert math.isfinite(val)
                observations.append([j,val])
                if strict and len(observations)<=6:assert row['curves'][stage][len(observations)-1]==[j,val],(stage,j,val,row['curves'][stage][len(observations)-1])
                if best is None or val<best[0]:best=(val,j,copy.deepcopy(m).requires_grad_(False))
                if goal is not None:
                    rank=(abs(math.log(val/goal)),j+offset,stage,j)
                    if match is None or rank<match[0]:match=(rank,copy.deepcopy(m).requires_grad_(False))
            if len(observations)%8==1 or j==epochs or j in [1,3,10,100]:
                print('curve',tag,stage,j,'val',val,'seconds',round(time.perf_counter()-start,1),flush=True)
        if j==epochs:break
        if alt:
            eta=cfg['eta']
            opt.param_groups[0]['lr']=eta*(.05+.95*(1+math.cos(math.pi*j/epochs))/2)
            loss.backward()
        else:
            loss.backward()
            ratio=j/max(1,epochs-1)
            for idx,group in enumerate(opt.param_groups):
                factor=.003+.997*(1.+math.cos(math.pi*ratio))*.5
                if idx==2:factor=.0001+.9999*.5*(1.+math.cos(math.pi*min(1.,ratio*2.)))
                group['lr']=group['base']*factor*(min(1.,(j+1)/200.) if stage=='LC' else 1.)
        opt.step()
    old=row['curves'][stage]
    assert [k[0] for k in observations]==[k[0] for k in old]
    drift=[abs(i[1]-j[1])for i,j in zip(observations,old)]
    result=dict(n=len(drift),seconds=time.perf_counter()-start,identical=drift.count(0.),max_abs=max(drift),
                best=best[:2],match=match[0] if match else None,curve=observations)
    record(tag+'_'+stage,result)
    print(tag,stage,'best',best[:2],'curve match',result['identical'],'of',len(drift),'max drift',max(drift),flush=True)
    if strict:assert max(drift)==0.,result['max_abs']
    return best,match

def case(tag):
    row=read('train_reference.json')[tag]
    unit=row['data']['train']['rms']/.006
    (x,y),tr=tensors(tag,row,'train')
    (v,w),va=tensors(tag,row,'val')
    D=tuple(a/unit for a in (x,y,v,w))
    # Selection is entirely from a new run's measured validation curve.
    A,_=train(tag,'L6',row,D)
    seed,_=train(tag,'IC',row,D)
    mid,m1=train(tag,'LI',row,D,seed[2],A[0],6300)
    best,m2=train(tag,'LC',row,D,mid[2],A[0],6300+mid[1])
    chosen=min([m1,m2],key=lambda x:x[0])
    selected=list(chosen[0])
    print(tag,'match',selected,'agrees',selected==row['match'],flush=True)
    (x,y),te=tensors(tag,row,'test')
    results={}
    mapping=read('design.json')[tag]['models']
    baselines=read('archive.json')[tag]
    for k,m in [('N1L6',A[2]),('N1LE',chosen[1]),('N1LC',best[2])]:
        p=root/mapping[k]['file'];assert sha(p)==mapping[k]['sha256']
        delta=[];digests={}
        with np.load(p,allow_pickle=False) as old:
            assert float(old['unit'])==unit
            for j in range(5):
                for code,t in [('w',m[2*j].weight.T),('b',m[2*j].bias)]:
                    a=t.detach().cpu().numpy()
                    d=code+str(j);digests[d]=arr(a)
                    delta.append(float(np.max(abs(a-old[d]))))
        P=assess(m,x/unit,y/unit)
        results[k]=dict(exact=delta.count(0.),max_abs=max(delta),hashes=digests,P=P,delta_P=P-baselines[k]['P'])
        print(tag,k,'arrays exact',delta.count(0.),'max drift',max(delta),'P',P,flush=True)
    record(tag+'_done',dict(train=tr,val=va,test=te,selection=selected,match=selected==row['match'],results=results,
        driver=sha(Path(__file__)),cuda=torch.version.cuda,torch=torch.__version__,numpy=np.__version__,
        gpu=torch.cuda.get_device_name(),python=sys.version))
    if strict:
        assert selected==row['match'] and all(r['exact']==10 and abs(r['delta_P'])<1e-10 for r in results.values())
if __name__=='__main__':
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(2)
    strict=os.environ.get('NS_STRICT','1')=='1'
    dest=Path(sys.argv[1])/'training'
    dest.mkdir(parents=True,exist_ok=True)
    for tag in sys.argv[2:] or ['S02']:
        assert not list(dest.glob(tag+'_*')), 'use a new result directory'
        case(tag)
