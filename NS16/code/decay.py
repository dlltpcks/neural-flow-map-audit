"""Paired implementation check of an analytic dissipation requirement.
This is an additional severity check, separate from the original gain counts.
"""
from flows import *
import margins as other
import time
def fp(b):
    assert b.dtype==bool
    return hashlib.sha256(np.packbits(b,axis=0).tobytes()).hexdigest()
def verify(root,tag):
    now=time.monotonic(); d=design[tag]
    f=Fluid(tag); order=np.random.default_rng(d['design']['order']).permutation(256)
    B=other.synth(order);measure=other.geometry(order)
    nets={s:Map(tag,k)for s,k in other.names.items()}
    alt={s:other.loadweights(d['models'][k])for s,k in other.names.items()}
    limit=math.exp(-2*d['design']['nu']*.01)
    assert d['design']['nu']==.0025 and str(other.device)==str(dev)
    ledger=other.read(root/'margins'/(tag+'.json'))
    blocks=[]
    for i in range(64):
        seed=4876100000+1000*int(tag[1:])+i
        info=ledger['blocks'][i]
        rpt=other.read(root/'replication'/tag/('b%02d.json'%i))
        dg,coeff=other.sampled(seed)
        assert seed==info['seed']==rpt['seed']and dg==info['sha_draw']==rpt['sha_draw']
        x=f.inputs(draw(seed,8192));x2=coeff@B
        sx=f.metric(x)
        sx2=measure(x2)
        block=dict(seed=seed,max_ref=rpt['sim_max'],settings={})
        for k in other.settings:
            r=int(k[1:]or 1)
            # Separate implementations of input synthesis, hidden nonlinearity and observables.
            u=f.metric(nets[k[0]].run(x,dose=r))
            ratio1=u/sx
            w=measure(other.predict(x2,alt[k[0]],r))
            ratio2=w/sx2
            bitsets=host(th.stack((ratio1>1,ratio2>1,ratio1>limit,ratio2>limit)))
            near=host(th.min(th.abs(ratio1-limit),0).values)
            delta=host(th.max(th.abs(ratio1-ratio2),0).values)
            a,b,c,e=bitsets
            assert np.all(a<=c)and np.all(b<=e)
            block['settings'][k]=dict(positive=a.sum(0).tolist(),decay=c.sum(0).tolist(),
                positive2=b.sum(0).tolist(),decay2=e.sum(0).tolist(),positive_diff=(a!=b).sum(0).tolist(),
                bound_diff=(c!=e).sum(0).tolist(),min_gap=near.tolist(),max_drift=delta.tolist(),
                hashes=[fp(z) for z in bitsets],ref_positive=info['choices'][k]['digest'])
        blocks.append(block)
        if (i+1)%8==0:print(tag,i+1,'seconds',round(time.monotonic()-now,1),flush=True)
    save(root/'decay',tag,dict(tag=tag,limit=limit,blocks=blocks,stamp=stamp(),
        alt=sha(home/'margins.py'),plan=sha(home/'decay_plan.md')))
if __name__=='__main__':
    for tag in design:verify(Path(sys.argv[1]),tag)
