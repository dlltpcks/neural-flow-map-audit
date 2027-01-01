"""Additional field-level uncertainty analysis. No resampling across trained pairs.
Resample complete rows of four binary flags by their counts, which is equivalent to
drawing individual fields with replacement. This avoids storing a B by 524288 array.
"""
from pathlib import Path
import csv,io,json,sys
import numpy as np
def analyze(folder,tag,m):
    n=524288;R=100000;seed=5129027100+int(tag[1:])*100+int(m=='Z')
    p=folder/'margins'/(tag+'.npz')
    codes=np.zeros(n,np.uint8)
    with np.load(p,allow_pickle=False)as z:
        for j,k in enumerate(['A','J','A0','J0']):
            q=z[k+'_'+m];assert np.all(q[:,1]>0)
            codes[q[:,0].astype(int)]|=np.uint8(1<<j)
    hist=np.bincount(codes,minlength=16)
    assert hist.sum()==n
    a,j,a0,j0=(np.arange(16)[:,None]>>np.arange(4)&1).T
    W=np.column_stack((j-a,a0-j0,(a0-a)-(j0-j)))
    q=hist@W
    assert q[2]==q[0]+q[1]
    # Verify the count contrast in the original tables independently from the saved row IDs.
    base=json.loads((folder/'replication'/tag/'total.json').read_text())
    s=[base['table'][x]['n'][int(m=='Z')] for x in ['N1L6','N1LE','N1L6_0','N1LE_0']]
    assert np.array_equal(hist@np.column_stack([a,j,a0,j0]),s)
    rng=np.random.default_rng(seed)
    indices=rng.multinomial(n,hist/n,size=R)
    result=indices@W
    assert np.array_equal(result[:,2],result[:,0]+result[:,1])
    intervals=np.quantile(result*(1.e6/n),[.025,.975],axis=0).T
    record=dict(run=tag,measure=m,draws=R,seed=seed,fields=n)
    record.update({'bin'+format(k,'02d'):int(u)for k,u in enumerate(hist)})
    for i,name in enumerate(['base_J_minus_A','removed_A_minus_J','interaction']):
        record[name]=q[i]*1.e6/n
        record[name+'_lo'],record[name+'_hi']=intervals[i]
    return record
def write(src,out):
    rows=[analyze(src,tag,m)for m in 'KZ'for tag in ('S02','S03','S04')]
    buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader();w.writerows(rows)
    fn=out/'interaction.csv'
    if fn.exists():assert fn.read_text()==buf.getvalue()
    else:
        with fn.open('x',newline='')as h:h.write(buf.getvalue())
    for r in rows:
        print(r['run'],r['measure'],*[round(r[n])for n in list(r)[-9:]])
if __name__=='__main__':write(Path(sys.argv[1]),Path(sys.argv[2]))
