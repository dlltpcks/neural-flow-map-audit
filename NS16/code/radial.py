"""Calibrate a single radial factor on 4096 fields and compare against the real odd edits."""
from flows import *
def run(tag,key,f):
    m=Map(tag,key);s=1590820000+100*int(tag[1:])
    x=f.inputs(draw(s,4096));target=m.local(x)[0];q=sq(x)[:,None]*x
    a=float((q*target).sum()/sq(q).sum())
    sign=np.sign(a);b=sign*rel(target,q)
    r=np.random.default_rng(19873157)
    index=r.permutation(512);flip=T(r.choice([-1.,1.],512))
    blocks=[]
    for j in range(16):
        c=draw(s+1+j,8192)
        x=f.inputs(c);xx=th.cat([x,-x]);parent=m.run(xx)
        d=m.local(x)[0];q=sq(x)[:,None]*x
        control=[d,a*q,sign*th.sqrt(sq(d)/sq(x))[:,None]*x,d[:,index]*flip,b*q]
        base=f.metric(xx)
        raw=f.metric(parent)>base
        union=raw.any(1);counts=[];err=[]
        for scale in [0.,2.]:
            edit=m.run(xx,dose=scale);y=f.metric(edit)>base
            union|=y.any(1)
            dy=edit-parent
            values=[];metrics=[]
            for z in control:
                delta=th.cat([z,-z])*(scale-1.)
                znew=f.metric(parent+delta)>base
                union|=znew.any(1)
                hit=znew&y;false=znew&~y;miss=y&~znew
                metrics.append(th.stack([v.sum(0)for v in [znew,hit,false,miss,hit&~raw,false&~raw,miss&~raw]],1))
                values.append(th.stack([sq(delta-dy).sum(),sq(dy).sum()]))
            err.append(th.stack(values));counts.append(th.stack(metrics))
        seen=host(union)
        z=f.truth(np.vstack((c,-c))[seen])
        assert bool((f.metric(z)<base[union]).all())
        blocks.append(dict(counts=host(th.stack(counts)).tolist(),err=host(th.stack(err)).tolist(),union=int(seen.sum())))
    num=np.sum([t['counts']for t in blocks],0)
    ss=np.sum([t['err']for t in blocks],0);I=np.sqrt(ss[:,:,0]/ss[:,:,1])
    ref=json.loads((home/'radial_reference.json').read_text())[tag][key]
    return dict(methods=ref['methods'],tag=tag,k=key,alpha=a,beta=b,counts=num.tolist(),I=I.tolist(),blocks=blocks,
                signed=262144,env=stamp(),delta=float(np.max(abs(I-ref['I']))),equal=bool(np.array_equal(num,ref['raw_counts'])))
if __name__=='__main__':
    for tag in sys.argv[2:] or list(design):
        f=Fluid(tag)
        for k in ['N1L6','N1LE','N1GCP']:
            r=run(tag,k,f);save(Path(sys.argv[1])/'radial',tag+'_'+k,r)
            print(tag,k,r['equal'],r['delta'],r['I'][0],flush=True)
            assert r['equal'] and r['delta']<1e-9
