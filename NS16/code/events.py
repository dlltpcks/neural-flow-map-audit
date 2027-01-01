"""Run from the extracted directory with python events.py stress out or python events.py dose out.
The same paired signed panels as the study. This is a reimplementation on existing test seeds.
Each panel records exact per-block counts. No weights are fitted and no threshold is optimized.
"""
from flows import *
import time
rs=[1.,0.,2.,.5,1.5,.9,1.1]
def run(tag,key,kind,b,f,m):
    dose=kind=='dose'
    seed=(1447711000+100*int(tag[1:])+b if dose else 1531020028+1000*f.idx+10_000_000*b)
    c=draw(seed,8192);x=f.inputs(c)
    xx=th.cat((x,-x)); base=f.metric(xx)
    def signs(Y):return f.metric(Y)>base
    out=[]; disp=None
    if dose:
        d,_=m.local(x)
        d=th.cat((d,-d))
        ref=m.run(xx); out=[signs(ref)]
        pred=[signs(ref+(r-1.)*d) for r in rs[1:]]
        changes=[]
        for r in rs[1:]:
            alt=m.run(xx,dose=r)
            out.append(signs(alt))
            dy=alt-ref;changes.append(th.stack([sq(dy-(r-1.)*d).sum(),sq(dy).sum()]))
        disp=host(th.stack(changes))
    else:
        parts=m.series(x)
        pred=[signs(both(m,parts,j)) for j in (3,7)]
        out=[signs(m.run(xx))]
    y=th.stack(out);p=th.stack(pred)
    union=host(y.any((0,2))|p.any((0,2)))
    index=np.flatnonzero(union)
    refpos=np.zeros(2,np.int64)
    if len(index):
        ytrue=f.truth(np.vstack((c,-c))[index])
        refpos=host((f.metric(ytrue)>=base[T(index)]).sum(0))
    n=host(y.sum(1));comp=y[1:] if dose else y[:1]
    fp=host((p&~comp).sum(1)); fn=host((~p&comp).sum(1))
    pair=host(y.view(len(out),2,8192,2).any(1).sum(1))
    # Per-input fingerprints can be used to verify equality of decisions across software implementations.
    bits=np.packbits(host(th.cat([y,p])),axis=1)
    return dict(block=b,seed=seed,sha=hashlib.sha256(bits.tobytes()).hexdigest(),actual=n.tolist(),
                pair=pair.tolist(),fp=fp.tolist(),fn=fn.tolist(),union=len(index),ref=refpos.tolist(),
                sums=(disp.tolist() if dose else None))
def group(folder,tag,key,kind,blocks):
    path=Path(folder)/kind/(tag+'_'+key)
    model=Map(tag,key);fl=Fluid(tag); t=time.time();st=stamp()
    for b in range(blocks):
        file=path/('%03d.json'%b)
        if file.exists():
            old=json.loads(file.read_text());assert old['identity']==st and old['case']==[kind,tag,key,b]
            continue
        v=run(tag,key,kind,b,fl,model)
        v.update(identity=st,case=[kind,tag,key,b])
        save(path,'%03d'%b,v)
        if b==0 or (b+1)%8==0:print(kind,tag,key,b+1,round(time.time()-t,1),v['actual'][0],v['ref'],flush=True)
    r=[json.loads((path/('%03d.json'%b)).read_text())for b in range(blocks)]
    a={k:np.sum([v[k]for v in r],0).tolist()for k in ['actual','pair','fp','fn','ref','union']}
    if kind=='dose':
        sums=np.sum([v['sums']for v in r],0)
        a.update(I=np.sqrt(sums[:,0]/sums[:,1]).tolist(),doses=rs)
    a.update(blocks=blocks,rows=16384*blocks)
    print('RESULT',tag,key,str(a)[:480],flush=True)
    if not (path/'total.json').exists():save(path,'total',a)
    assert json.loads((path/'total.json').read_text())==a
if __name__=='__main__':
    mode,folder=sys.argv[1:3]
    assert mode in ('stress','dose')
    N=32 if mode=='dose' else 128
    if len(sys.argv)>3:N=int(sys.argv[3])
    for tag in design:
        for k in design[tag]['models']:
            if k=='N1LC' and mode=='dose':continue
            group(folder,tag,k,mode,N)
