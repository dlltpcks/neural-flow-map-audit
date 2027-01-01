"""Check every layer mask from two independent software paths and measure the joint crossings."""
from pathlib import Path
import csv,json,hashlib,itertools,sys
import numpy as np
from read_subsets import sha,read,name,code
def count(a):return np.count_nonzero(a,axis=-2)
def label(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def report(root,out):
    runs={};rows=[];files=0;mism=[];total=0
    tags=['S02','S03','S04']
    order=sorted(range(16),key=lambda k:(k.bit_count(),name(k)))
    for tag in tags:
        masks=root/'subsets_verify'/(tag+'.npz')
        alternate=read(masks.with_suffix('.json'))
        for a,b in [('library','margins.py'),('driver','subsets_verify.py'),('plan','subsets_verify_plan.md'),('design','design.json')]:
            assert alternate[a]==sha(code/b)
        assert sha(masks)==alternate['sha256']and alternate['tag']==tag
        original=read(root/'subsets'/(tag+'.json'))['blocks']
        assert len(alternate['draws'])==len(original)==64
        with np.load(masks,allow_pickle=False)as src:
            assert set(src.files)=={'A','J'}
            for fit in 'AJ':
                flags=src[fit]
                assert flags.shape==(64,2,16,1024,2)and flags.dtype==np.uint8
                hist=np.zeros((4,2),dtype=np.int64)
                exact=np.zeros((16,2),dtype=np.int64)
                fp=np.zeros_like(exact);fn=np.zeros_like(exact);gains=np.zeros_like(exact)
                for b,r in enumerate(original):
                    assert [r['seed'],r['sha_draw']]==alternate['draws'][b]
                    a,p=np.unpackbits(flags[b],axis=2).astype(bool)
                    assert a.shape==p.shape==(16,8192,2)
                    for i,rec in enumerate(r['results'][fit]['masks']):
                        if label(flags[b,0,i])!=rec['digest']:
                            mism.append(dict(tag=tag,fit=fit,block=b,mask=i))
                        files+=1;total+=a[i].size
                    base=a[0]
                    fresh=a&~base
                    new=fresh[15]
                    seen=np.zeros_like(base)
                    for i in order[1:]:
                        hist[i.bit_count()-1]+=count(new&a[i]&~seen)
                        seen|=a[i]
                    gains+=count(fresh)
                    exact+=count(a);fp+=count(~a&p);fn+=count(a&~p)
                assert np.array_equal(hist.sum(0),gains[-1])
                assert not any((fp+fn)[[0,1,2,4,8]].ravel())
                z=dict(minimum=hist.tolist(),new=gains.tolist(),positive=exact.tolist(),
                   sum_fp=fp.tolist(),sum_fn=fn.tolist())
                runs[tag+fit]=z
                for j,ch in enumerate('KZ'):
                    for i in order:
                        rows.append(dict(run=tag,fit=fit,measure=ch,mask=i,layers=name(i),
                          positives=exact[i,j],new=gains[i,j],added_fp=fp[i,j],added_fn=fn[i,j],
                          **{'minimum_'+str(s+1):hist[s,j]if i==15 else''for s in range(4)}))
    groups={}
    for f in 'AJ':
        agg={k:np.sum([runs[t+f][k] for t in tags],axis=0).tolist()for k in runs['S02A']}
        groups[f]=agg
        print(f,agg['minimum'],'new',agg['new'][15],'add misses',agg['sum_fp'][15],agg['sum_fn'][15])
    print(files,'pairs of masks',total,'individual signs',len(mism),'non-identical pairs of masks')
    assert files==6144 and total==100663296 and len(rows)==192
    out.mkdir(parents=True,exist_ok=True)
    with (out/'subset_flags.json').open('x')as h:
        json.dump(dict(records=files,decisions=total,mismatches=mism,runs=runs,groups=groups),h,allow_nan=False,indent=1)
    with (out/'subset_flags.csv').open('x',newline='')as h:
        w=csv.DictWriter(h,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    if mism:print('Check differences before interpreting counts in the alternate calculation.')
if __name__=='__main__':report(Path(sys.argv[1]),Path(sys.argv[2]))
