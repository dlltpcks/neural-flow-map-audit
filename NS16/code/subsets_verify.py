"""Second implementation of layer masks. Iterative expansion with explicit GELU third derivative.
Save packed per-field decisions before comparison with the other implementation.
"""
import margins as h
import sys,time,math,json
from pathlib import Path
import numpy as np
import torch as t
root=Path(__file__).resolve().parent
def sha(p):return h.hashbytes(p.read_bytes())
def scorer(m,score):
    s,w=h.loadweights(m)
    baseline=t.zeros(512,device=h.device)
    entry=[]
    for weight,bias in w[:-1]:
        q=baseline@weight+bias
        coefficient=(q*q-4)*q*t.exp(-q*q/2)/(6*math.sqrt(2*math.pi))
        entry.append((weight,bias,q,coefficient))
        baseline=h.g(q)
    matrix=h.tensor(np.array([[float(bool(u&(1<<i)))for i in range(4)]for u in range(16)]))
    def run(x):
        n=len(x);bound=score(x)
        z=x/s
        # The first half skips the new bit, the second half turns it on.
        for a,b,q,c in entry:
            p=t.addmm(b,z,a)
            y=h.g(p)
            z=t.cat((y,y-c*(p-q)**3),dim=0)
        o=t.addmm(w[-1][1],z,w[-1][0])*s
        y=o.view(16,n,512)
        d=t.stack([(y[1<<i]-y[0]).flatten() for i in range(4)])
        additive=y[0]+(matrix@d).reshape(16,n,512)
        a=score(o).view(16,n,2)>bound
        guessed=score(additive.flatten(0,1)).view(16,n,2)>bound
        return t.stack((a,guessed))
    return run
def make(tag,dest):
    started=time.monotonic()
    cfg=h.read(root/'design.json')[tag]
    order=np.random.default_rng(cfg['design']['order']).permutation(256)
    synth=h.synth(order);measure=h.geometry(order)
    nets={k:scorer(cfg['models'][h.names[k]],measure)for k in 'AJ'}
    seeds=[];out={k:[]for k in nets}
    for i in range(64):
        seed=4876100000+1000*int(tag[1:])+i
        digest,a=h.sampled(seed)
        x=a@synth;seeds.append([seed,digest])
        for k,run in nets.items():
            v=t.cat([run(q)for q in x.split(512)],dim=2).cpu().numpy()
            assert v.shape==(2,16,8192,2)
            out[k].append(np.packbits(v,axis=2))
        if i==0 or (i+1)%8==0:print(tag,i+1,round(time.monotonic()-started,2),flush=True)
    p=dest/'subsets_verify';p.mkdir(parents=True,exist_ok=True)
    file=p/(tag+'.npz')
    with file.open('xb')as w:np.savez_compressed(w,**{k:np.stack(y)for k,y in out.items()})
    r=dict(tag=tag,draws=seeds,sha256=sha(file),library=sha(root/'margins.py'),driver=sha(Path(__file__)),
           plan=sha(root/'subsets_verify_plan.md'),design=sha(root/'design.json'),torch=str(t.__version__),numpy=np.__version__)
    with file.with_suffix('.json').open('x')as w:json.dump(r,w,indent=1)
if __name__=='__main__':
    # Bound allocator use in the shared execution environment.
    if h.device.startswith('cuda') and t.cuda.get_device_properties(0).total_memory>16*2**30:
        t.cuda.set_per_process_memory_fraction(.085)
    for tag in ('S02','S03','S04'):make(tag,Path(sys.argv[1]))
