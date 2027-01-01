"""Re-evaluation kernels. No imports from the training project. Units are raw velocity.
Double precision is essential. This code consumes ordinary NPZ files, never pickle.
"""
from pathlib import Path
import json, hashlib, os, math, itertools, sys
import numpy as np
import torch as th
from torch.nn import functional as nn
th.set_grad_enabled(False)
th.set_num_threads(int(os.getenv("NS_THREADS","3")))
th.backends.cuda.matmul.allow_tf32=False
th.set_default_dtype(th.float64)
dev=os.getenv("NS_DEVICE","cuda" if th.cuda.is_available() else "cpu")
def T(x):return th.as_tensor(x,device=dev)
def host(x):return x.detach().cpu().numpy()
def rel(x,y):return float(th.linalg.vector_norm(x)/th.linalg.vector_norm(y))
def sq(x):return x.square().sum(-1)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
home=Path(__file__).resolve().parent
design=json.loads((home/'design.json').read_text())
wave=np.array([(i,j) for i in range(6) for j in range(-5,6) if i>0 or j>0])
ij=np.array(list(itertools.combinations(range(60),2)))
def zeros_of_physics():
    a,b=wave[ij].transpose(1,0,2)
    return ((a[:,0]*b[:,1]==b[:,0]*a[:,1])|((a*a).sum(1)==(b*b).sum(1))|
            ((abs(a+b).max(1)>5)&(abs(a-b).max(1)>5)))
def draw(seed,n):
    g=np.random.default_rng(seed)
    cnt=g.integers(8,25,n)
    idx=g.random((n,60)).argsort(axis=1).argsort(axis=1)<cnt[:,None]
    return idx*g.uniform(.25,.75,idx.shape)*np.exp(1j*g.uniform(-np.pi,np.pi,idx.shape))
class Fluid:
    def __init__(self,tag):
        self.tag=tag; d=design[tag]; self.idx=d['idx']; self.desc=d['design']
        shuffle=np.random.default_rng(self.desc['order']).permutation(256)
        self.cols=T((2*shuffle[:,None]+np.arange(2)).ravel())
        f=T(np.fft.fftfreq(16)*16); p,q=th.meshgrid(f,f,indexing='ij')
        self.k2=p*p+q*q
        scale=self.k2.clamp_min(1.)
        self.mult=th.stack([1j*q/scale,-1j*p/scale,1j*p,1j*q])
        self.keep=(self.k2>0)&(p.abs()<=5)&(q.abs()<=5)
        z=np.eye(60,dtype=np.complex128)
        B=self.inputs(np.vstack((z,1j*z)))
        self.amp=sq(B).sqrt()
        self.V=B/self.amp[:,None]
        self.w=T(np.tile((wave**2).sum(1),2).astype('float64'))
        assert float((self.V@self.V.T-th.eye(120,device=dev)).abs().max())<1e-12
    def modes(self,c):
        out=np.zeros((len(c),16,16),np.complex128)
        a,b=wave.T
        out[:,a,b]=c
        out[:,-a,-b]=c.conj()
        return T(out)
    def vel(self,z):
        v=th.fft.ifft2(z[:,None]*self.mult[:2],norm='forward').real
        return v.movedim(1,3).reshape(len(z),512)[:,self.cols]
    def inputs(self,c):
        return th.cat([self.vel(self.modes(C)) for C in np.array_split(c,math.ceil(len(c)/1024))])
    def rhs(self,z):
        a,b,p,q=th.fft.ifft2(z[:,None]*self.mult,norm='forward').real.unbind(dim=1)
        return (-self.desc['nu']*self.k2*z-th.fft.fft2(a*p+b*q,norm='forward'))*self.keep
    def truth(self,c,sub=8):
        if len(c)==0:return th.empty((0,512),device=dev)
        out=[]; dt=.01/sub
        for C in np.array_split(c,math.ceil(len(c)/512)):
            z=self.modes(C)
            for _ in range(sub):
                f=self.rhs(z); g=self.rhs(z+dt*f/2)
                h=self.rhs(z+dt*g/2); b=self.rhs(z+dt*h)
                z=z+(dt/6)*(f+2*g+2*h+b)
            out.append(self.vel(z))
        return th.cat(out)
    def metric(self,x):
        return th.stack([sq(x),((x@self.V.T).square()*self.w).sum(1)],1)
    def ratio(self,x,y):
        return self.metric(y)/self.metric(x)-1
def deriv(a):
    p=th.exp(-.5*a*a)/math.sqrt(2*math.pi)
    C=th.special.ndtr(a)
    # Use derivatives of Phi and d^r (a Phi(a)) = a Phi^(r) + r Phi^(r-1).
    v=[C,p,-a*p]
    for j in range(2,7):v.append(-a*v[-1]-(j-1)*v[-2])
    return [None]+[(a*v[j]+j*v[j-1])/math.factorial(j) for j in range(1,8)]
class Map:
    def __init__(self,tag,name):
        m=design[tag]['models'][name];p=home/m['file']
        if sha(p)!=m['sha256']:raise ValueError('checkpoint digest mismatch')
        with np.load(p,allow_pickle=False) as d:
            self.s=float(d['unit'])
            self.W=[T(d['w'+str(j)]).double() for j in range(5)]
            self.b=[T(d['b'+str(j)]).double() for j in range(5)]
        self.origin()
    def origin(self):
        self.q=[];self.a=[]
        h=th.zeros(512,device=dev)
        for w,b in zip(self.W[:4],self.b[:4]):
            q=h@w+b
            self.q.append(q);self.a.append(deriv(q))
            h=nn.gelu(q)
        self.y0=(h@self.W[4]+self.b[4])*self.s
    def run(self,x,dose=1.,gate=None):
        h=x/self.s
        for i in range(4):
            p=h@self.W[i]+self.b[i]
            h=nn.gelu(p)
            if dose!=1.:
                q=self.q[i]
                h=h+(dose-1)*((h-nn.gelu(2*q-p))*.5-self.a[i][1]*(p-q))
            if gate is not None and i==gate[0]:h=h+gate[1]
        return (h@self.W[4]+self.b[4])*self.s
    def local(self,x):
        z=x/self.s;gates=[];src=None
        for i in range(4):
            w=self.W[i];a=self.a[i]
            t=z@w
            z=t*a[1]
            gates.append(-a[2]*t.square())
            d=a[3]*t.pow(3)
            src=d if src is None else (src@w)*a[1]+d
        return src@(self.W[-1]*self.s),gates
    def series(self,x,deg=7,gate=None):
        # Independent truncated power-series composition in a formal scalar r multiplying x.
        # Linear maps operate coefficient by coefficient. Nonconstant powers use Cauchy products.
        h=[x/self.s]
        for i in range(4):
            a=self.a[i]
            z=list((th.cat(h)@self.W[i]).split(len(x)))
            if i==0:
                h=[a[j]*z[0].pow(j) for j in range(1,deg+1)]
            else:
                h=[v*a[1] for v in z]
                prod=z
                for k in range(2,deg+1):
                    prod=[sum((prod[m]*z[j-m] for m in range(1,j+1)),prod[0]*z[j]) for j in range(deg-k+1)]
                    for j,p in enumerate(prod):h[j+k-1].addcmul_(p,a[k])
            if gate is not None and gate[0]==i:h[1]=h[1]+gate[1]
        return list((th.cat(h)@(self.W[4]*self.s)).split(len(x)))
def both(m,terms,d):
    odd=sum(terms[:d:2]);even=sum(terms[1:d:2],m.y0)
    return th.cat((even+odd,even-odd))
def save(folder,name,rec):
    f=Path(folder)
    f.mkdir(exist_ok=True,parents=True)
    dst=f/(name+'.json')
    if dst.exists():raise FileExistsError(dst)
    tmp=dst.with_suffix('.pending')
    with tmp.open('x') as w:json.dump(rec,w,ensure_ascii=False,indent=1,allow_nan=False)
    tmp.replace(dst)
def stamp():
    return {'device':str(dev),'gpu':th.cuda.get_device_name() if dev.startswith('cuda') else None,
            'python':sys.version.split()[0],'torch':str(th.__version__),'numpy':np.__version__,
            'kernel':sha(Path(__file__)),'driver':sha(Path(sys.argv[0])),'design':sha(home/'design.json')}
