"""Independent physical margin calculation. Only common inputs are specifications and NPZ weights.
Requires a fresh-panel ledger for cross-checking the selected draws after evaluation.
"""
from pathlib import Path
import json,sys,hashlib,math,os,time
import numpy as np
import torch as t

t.set_grad_enabled(False)
t.set_num_threads(2)
t.set_default_dtype(t.float64)
t.backends.cuda.matmul.allow_tf32=False
root=Path(__file__).resolve().parent
device=os.getenv('NS_DEVICE','cuda'if t.cuda.is_available()else 'cpu')
def tensor(v):return t.tensor(np.asarray(v),device=device)
def hashbytes(q):return hashlib.sha256(q).hexdigest()
def read(f):return json.loads(f.read_text())
names={'A':'N1L6','J':'N1LE','B':'N1LC','G':'N1GCP'}
settings=['A','J','B','G','A0','J0','A2','J2']
def synth(order):
    waves=np.argwhere(np.ones((6,11)))-np.array([0,5])
    waves=waves[6:]
    assert len(waves)==60 and tuple(waves[0])==(0,1)
    points=np.indices((16,16)).reshape(2,-1)
    phase=(2*np.pi/16)*(waves@points)
    directions=(2j*waves[:,::-1]*[1,-1])/np.sum(waves**2,1,keepdims=True)
    basis=np.exp(1j*phase[:,:,None])*directions[:,None,:]
    B=basis[:,order].reshape(60,512)
    return tensor(np.concatenate([B.real,-B.imag]))
def sampled(seed):
    rng=np.random.default_rng(seed)
    lengths=rng.integers(8,25,size=8192)
    priority=rng.random((8192,60))
    keep=np.zeros_like(priority,dtype=bool)
    take=priority.argsort(1)
    np.put_along_axis(keep,take,np.arange(60)<lengths[:,None],axis=1)
    ampl=keep*rng.uniform(.25,.75,size=keep.shape)
    coeff=ampl*np.exp(1j*rng.uniform(-np.pi,np.pi,size=keep.shape))
    return hashbytes(coeff.tobytes()),tensor(np.hstack([coeff.real,coeff.imag]))
def loadweights(m):
    f=root/m['file']
    assert hashbytes(f.read_bytes())==m['sha256']
    with np.load(f,allow_pickle=False)as z:
        return float(z['unit']),[(tensor(z['w'+str(j)]).double(),tensor(z['b'+str(j)]).double())for j in range(5)]
def phi(u):return t.erfc(-u*math.sqrt(.5))*.5
def g(u):return u*phi(u)
def predict(x,model,r):
    s,wb=model
    y=x/s
    z=t.zeros(512,device=device)
    for w,b in wb[:4]:
        a=t.addmm(b,y,w)
        if r==1:y=g(a)
        else:
            q=z@w+b
            d=phi(q)+q*t.exp(-.5*q*q)/math.sqrt(2*math.pi)
            # Even and odd projections, followed by a separately retained first-order part.
            v=g(a);rev=g(q+q-a)
            y=.5*(v+rev)+.5*r*(v-rev)+(1-r)*(a-q)*d
            z=g(q)
    return t.addmm(wb[4][1],y,wb[4][0])*s
def geometry(order):
    undo=tensor(np.argsort(order))
    modes=tensor(np.arange(-5,6))
    a=modes[:,None];b=modes[None,:]
    def stats(v):
        u=v.reshape(len(v),256,2).index_select(1,undo).reshape(-1,16,16,2)
        f=t.fft.fft2(u,dim=(1,2),norm='forward')[:,a,b]
        curl=a*f[:,:,:,1]-b*f[:,:,:,0]
        return t.stack([t.sum(u*u,dim=(1,2,3)),256*t.sum(curl.abs()**2,dim=(1,2))],1)
    return stats
def calculate(path,tag):
    cfg=read(root/'design.json')[tag]
    order=np.random.default_rng(cfg['design']['order']).permutation(256)
    B=synth(order)
    stats=geometry(order)
    maps={k:loadweights(cfg['models'][v])for k,v in names.items()}
    d=path/'margins';d.mkdir(exist_ok=True,parents=True)
    summary=d/(tag+'.json');file=d/(tag+'.npz')
    assert not summary.exists() and not file.exists()
    start=time.monotonic()
    records=[];events={key+'_'+m:[]for key in settings for m in 'KZ'}
    for i in range(64):
        seed=4876100000+1000*int(tag[1:])+i
        sha,h=sampled(seed);x=h@B
        base=stats(x)
        assert bool(t.all(base>0))
        z=t.stack([stats(predict(x,maps[k[0]],int(k[1:]or '1')))for k in settings])
        margin=((z-base[None])/base[None]).cpu().numpy()*1e6
        assert np.isfinite(margin).all()
        record={'seed':seed,'sha_draw':sha,'block':i,'choices':{}}
        ref=read(path/'replication'/tag/('b%02d.json'%i))
        assert ref['sha_draw']==sha and ref['seed']==seed
        for k,M in zip(settings,margin):
            s=M>0
            fmt=names[k[0]]+('_'+k[1:]if len(k)==2 else '')
            record['choices'][k]=dict(counts=s.sum(axis=0).tolist(),ref=ref['table'][fmt]['n'],
                         digest=hashbytes(np.packbits(s,axis=0).tobytes()),nearest=np.min(np.abs(M),0).tolist())
            for j,metric in enumerate('KZ'):
                row=np.flatnonzero(s[:,j])
                events[k+'_'+metric].append(np.column_stack([8192*i+row,M[row,j]]))
        records.append(record)
        if not i or (i+1)%8==0:
            print(tag,i+1,round(time.monotonic()-start,1),'s',sum(c['counts']!=c['ref']for b in records for c in b['choices'].values()),'different count blocks',flush=True)
        if (d/'STOP').exists():raise RuntimeError('Manual stop')
    with file.open('xb') as h:np.savez_compressed(h,**{k:np.concatenate(a)for k,a in events.items()})
    info=dict(blocks=records,tag=tag,file=hashbytes(file.read_bytes()),driver=hashbytes(Path(__file__).read_bytes()),
              panel=hashbytes((root/'design.json').read_bytes()),torch=str(t.__version__),numpy=np.__version__)
    with summary.open('x')as h:json.dump(info,h,allow_nan=False,indent=1)
if __name__=='__main__':
    for tag in sys.argv[2:] or ['S02','S03','S04']:calculate(Path(sys.argv[1]),tag)
