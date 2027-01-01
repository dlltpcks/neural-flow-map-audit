"""Check earlier and later fits against archived per-field signs. No training.
Uses the same antithetic fields as the local odd-response dose experiment.
"""
from flows import *
import time
folder=home/'precedents'
class Earlier(Map):
    def __init__(self,old,key):
        m=old['earlier'][key];p=folder/m['file']
        assert sha(p)==m['sha256']
        with np.load(p,allow_pickle=False)as d:
            self.s=float(d['unit'])
            self.W=[T(d['w'+str(j)]).double()for j in range(5)]
            self.b=[T(d['b'+str(j)]).double()for j in range(5)]
        self.origin()
def evaluate(out,tag):
    start=time.monotonic()
    old=json.loads((folder/'index.json').read_text())[tag]
    assert sha(folder/old['bits'])==old['sha']
    with np.load(folder/old['bits'],allow_pickle=False)as r:
        bits=np.unpackbits(r['bits'],axis=2).astype(bool)
    assert bits.shape==(32,4,16384,2)
    ids=['A6','IC','N1L6','N1LE']
    M=[Earlier(old,key)if key in ids[:2]else Map(tag,key)for key in ids]
    rates=old['models']
    f=Fluid(tag)
    scores={k:{}for k in ids}
    for s,name in [('test','P'),('val','Pv')]:
        c=draw(f.desc['seed'][s],6000)
        x=f.inputs(c);y=f.truth(c)
        for k,m in zip(ids,M):
            val=rel(m.run(x)-y,y-x)
            scores[k][name]=val
            assert abs(val-rates[k][name])<1e-9,(tag,k,name,val,rates[k][name])
    path=json.loads((home/'train_reference.json').read_text())[tag]['curves']['IC']
    winner=min(path,key=lambda h:abs(math.log(h[1]/scores['A6']['Pv'])))
    assert abs(winner[1]-scores['IC']['Pv'])<1e-9 and winner[0]==rates['IC']['step']
    blocks=[]
    for b in range(32):
        seed=1447711000+int(tag[1:])*100+b
        c=draw(seed,8192)
        x=f.inputs(c);xx=th.cat((x,-x));base=f.metric(xx)
        z=host(th.stack([f.metric(m.run(xx))>base for m in M]))
        assert np.array_equal(z,bits[b]),(tag,b,int((z!=bits[b]).sum()))
        union=np.flatnonzero(z.any(axis=(0,2)))
        y=f.truth(np.vstack([c,-c])[union])
        max_ratio=host((f.metric(y)/base[T(union)]-1.).amax(0))
        assert max_ratio.max()<0
        blocks.append(dict(seed=seed,union=len(union),worst_ref=max_ratio.tolist(),
            counts=z.sum(1).tolist(),sha=hashlib.sha256(np.packbits(z,axis=1).tobytes()).hexdigest()))
        if (b+1)%8==0:print(tag,b+1,round(time.monotonic()-start,2),flush=True)
    save(Path(out)/'history',tag,dict(scores=scores,blocks=blocks,model_ids=ids,stamp=stamp(),
        source=sha(folder/'index.json'),matched=winner))
if __name__=='__main__':
    for tag in design:evaluate(sys.argv[1],tag)
