"""Verify the input scale independently, document every source seed, and test
for duplicate (or sign reversed) draws in the main panels. No torch or FFT.
The maximum absolute real and imaginary parts are an even invariant, hence
distinct key pairs are sufficient to exclude an identical or negated input.
They do not show statistical independence or separate distributions.
"""
from pathlib import Path
import hashlib,json,csv,io,sys,time,math
import numpy as np
root=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def draw(seed,n):
    rng=np.random.default_rng(seed)
    nactive=rng.integers(8,25,n)
    rank=rng.random((n,60))
    pos=np.argsort(rank,axis=1)
    use=np.empty((n,60),bool)
    np.put_along_axis(use,pos,np.arange(60)<nactive[:,None],axis=1)
    radius=rng.uniform(.25,.75,(n,60))
    phase=rng.uniform(-np.pi,np.pi,(n,60))
    z=(radius*use)*np.exp(1j*phase)
    z[~use]=0
    return z
def each(r,tag):
    ref=read(root/'train_reference.json')[tag]
    d=int(tag[1:]);offset=r['idx']*1000
    for part in ('train','val','test'):
        assert ref['seed'][part]==r['design']['seed'][part]
        yield part,0,ref['seed'][part],r['design']['split'][part],ref['data'][part]['rms']if part=='train'else None
    yield 'isolated',0,1531020001+offset,2048,None
    for block in range(64):yield 'new',block,4876100000+1000*d+block,8192,None
    for block in range(128):yield 'stress_draws',block,1531020028+offset+10_000_000*block,8192,None
    for block in range(32):yield 'dose_draws',block,1447711000+100*d+block,8192,None
    for block in range(128):yield 'external_bank',block,1635910000+1000*d+block,16384,None
def write(p,txt):
    if p.exists():assert p.read_text()==txt,p
    else:
        with p.open('x',encoding='utf8',newline='')as f:f.write(txt)
def audit(base,out):
    start=time.monotonic()
    out.mkdir(exist_ok=True,parents=True)
    design=read(root/'design.json');ref=read(root/'train_reference.json')
    k=np.array([a*a+b*b for a in range(6)for b in range(-5,6)if a or b>0])
    assert len(k)==60
    summary={};rows=[];keys=[];scale={}
    checked=0
    for tag,meta in design.items():
        before=None
        for sample,i,seed,n,rms in each(meta,tag):
            if sample!=before:
                print(tag,sample,round(time.monotonic()-start,2),'s',flush=True);before=sample
            z=draw(seed,n)
            # Sign of floating zeros is immaterial to this check. Hash the canonical mask and active coefficients.
            if sample in ('train','val','test','new'):
                u=np.random.default_rng(seed)
                count=u.integers(8,25,n)
                mask=u.random((n,60)).argsort(1).argsort(1)<count[:,None]
                other=mask*u.uniform(.25,.75,mask.shape)*np.exp(1j*u.uniform(-np.pi,np.pi,mask.shape))
                target=ref[tag]['data'][sample]['coeff']if sample!='new'else read(base/'replication'/tag/('b%02d.json'%i))['sha_draw']
                assert np.array_equal(z,other)and hashlib.sha256(other.tobytes()).hexdigest()==target
                checked+=1
            if rms is not None:
                # Both conjugates contribute, with the sum over two components divided by two.
                measured=math.sqrt(float(np.mean(np.sum((z.real*z.real+z.imag*z.imag)/k,axis=1))))
                assert abs(measured-rms)<1.e-14
                assert all(v['unit']==rms/.006 for v in meta['models'].values())
                scale[tag]=dict(spec=rms,parseval=measured,absolute=abs(measured-rms))
            assert np.isfinite(z).all()
            keys.append(np.column_stack((np.max(np.abs(z.real),axis=1),np.max(np.abs(z.imag),axis=1))).view('V16').ravel())
            rows.append(dict(tag=tag,panel=sample,block=i,seed=seed,rows=n,canonical_sha256=hashlib.sha256(z.tobytes()).hexdigest()))
            summary[sample]=summary.get(sample,0)+n
    unique_seed_count=len(set(q['seed']for q in rows))
    a=np.concatenate(keys);del keys
    # Sorting a contiguous void array compares each pair as 16 bytes. No per-key hashing.
    a.sort(kind='quicksort')
    collisions=int(np.count_nonzero(a[:-1]==a[1:]))
    result=dict(N=len(a),panels=summary,blocks=len(rows),distinct_seeds=unique_seed_count,
                confirmed_draw_digests=checked,even_key_collisions=collisions,normalization=scale)
    buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader();w.writerows(rows)
    write(out/'draws.csv',buf.getvalue());write(out/'samplecheck.json',json.dumps(result,indent=1,allow_nan=False)+'\n')
    print(result,'elapsed',time.monotonic()-start,flush=True)
    assert checked==201 and sum(summary.values())==len(a)
if __name__=='__main__':audit(Path(sys.argv[1]),Path(sys.argv[2]))
