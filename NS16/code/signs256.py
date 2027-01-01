"""Independent replay of the 256 earlier fourth-layer rotations in the S01 development fit.
Usage: python signs256.py NS16_earlier.zip Signs256_S01.npz RESULT
Requires the unmodified matrix evidence, not the older training source or a pickle file.
"""
import prior
from surgery import *
from finalcheck import record,table
expected='2c177665d59f906df32980808b79a5ebe3ab0185b2ab5c4c40fb29eb6409c018'
def expand(M,z,a):
    n=z.shape[1]
    m=th.zeros(n,n,device=dev)
    rows,cols=th.triu_indices(n,n,offset=1,device=dev)
    m[rows,cols]=a
    ortho=th.linalg.matrix_exp(m-m.T)
    return M+M@z@(ortho-th.eye(n,device=dev))@z.T,ortho
def replay(path,signs,out):
    assert sha(signs)==expected
    with zipfile.ZipFile(path)as z:
        d=json.loads((home/'historical.json').read_text())['oldS01']
        assert z.read('historical.json')==(home/'historical.json').read_bytes()
        m=prior.reader(z,d)
    design['S01']=dict(idx=0,design=d['design']);f=Fluid('S01')
    with np.load(signs,allow_pickle=False)as h:
        arrays={k:h[k] for k in h.files}
    indices=arrays['indices']
    labels=np.array(list(itertools.product([-1,1],repeat=2)))
    assert np.array_equal(arrays['orders'],list(itertools.product(range(4),repeat=4)))
    assert np.array_equal(labels[arrays['orders']],arrays['requests'])
    axes=T(arrays['Z']);assert axes.shape==(512,271)
    unit=th.eye(271,device=dev)
    assert float((axes.T@axes-unit).norm())<1.e-10
    assert rel(m.W[3]@axes-T(arrays['WZ']),T(arrays['WZ']))<1.e-11
    x=[];y=[]
    for kind in ('train','val','test'):
        c=prior.coeffs(f.desc,kind);x.append(f.inputs(c));y.append(f.truth(c))
    x=th.cat(x);y=th.cat(y);assert len(x)==40000
    for key,u in [('anchor',x),('truth',y)]:
        assert rel(u[indices]-T(arrays[key]),u[indices])<1e-11
    hidden=x/m.s
    for w,b in zip(m.W[:3],m.b[:3]):hidden=nn.gelu(hidden@w+b)
    def run(w):
        return (nn.gelu(hidden@w+m.b[3])@m.W[4]+m.b[4])*m.s
    base=run(m.W[3]);den=sq(base-y)
    rank=host(sq(f.ratio(x[:28000],base[:28000]))).argsort(kind='stable')[:4]
    assert np.array_equal(rank,indices)
    assert rel(base[indices]-T(arrays['original']),base[indices])<1.e-9
    assert (f.ratio(x[indices],y[indices])<0).all()
    original=coeffs(m,f);spec=sv(m)
    rec=[];ti=time.monotonic()
    split=[slice(28000),slice(28000,34000)]
    Y0=base[indices]
    for i,t in enumerate(arrays['upper']):
        wr,O=expand(m.W[3],axes,T(t))
        r=copy.copy(m);r.W=m.W.copy();r.W[3]=wr;r.origin()
        evidence=cert(m,r,f,original,spec,[unit,unit,O])
        val=run(wr)
        assert rel(r.run(x[indices])-val[indices],Y0)<1.e-11
        loss=sq(val-y);raw=loss/den-1.
        budget=rel(val[:28000]-base[:28000],base[:28000]-y[:28000])
        scores=host(f.ratio(x[indices],val[indices]))
        shift=abs(scores-arrays['responses'][i]).max()
        margin=float((scores*arrays['requests'][i]).min())
        within=max(float(raw[s].abs().max())for s in split)
        pooled=max(abs(float(loss[s].sum()/den[s].sum()-1))for s in split)
        control=(within<=1.e-7 and pooled<=1.e-7 and abs(budget/.0075-1.)<1.e-5 and
           max(evidence[q]for q in ('orth','gram','sv'))<1.e-10 and max(evidence.values())<1.e-7)
        rec.append(dict(order=i,protected=control,success=(control and margin>0),strict=(control and margin>1.e-9),
           margin=margin,gap=float(shift),individual=within,pooled=pooled,budget=budget,held_max=float(raw[34000:].abs().max()),
           **evidence))
        if i<2 or (i+1)%32==0: print(i+1,round(time.monotonic()-ti,2),rec[-1],flush=True)
    summary=dict(n=len(rec),tag='S01',parent=d['sha256'],input_hash=expected,sites=indices.tolist(),coverage=len(np.unique(arrays['orders'],axis=0)),
         protected=sum(s['protected']for s in rec),passed=sum(s['success']for s in rec),strict=sum(s['strict']for s in rec),
         min_margin=min(s['margin'] for s in rec),maxima={k:max(s[k] for s in rec) for k in list(rec[0])[5:]},stamp=stamp())
    record(out/'S01.json',summary);table(out/'S01.csv',rec)
    print(summary)
    assert summary['coverage']==summary['passed']==256 and summary['maxima']['gap']<1.e-9
if __name__=='__main__':replay(Path(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3])/'signs')
