"""Re-evaluate every recorded gain of unmodified parents and one control per block.
Linux/x86-64 reference uses NumPy long double (64 significant bits including the implicit bit).
No PyTorch, no FFT, and no library evaluation of GELU or erf.
"""
from pathlib import Path
import os,sys,math,json,hashlib,time
import numpy as np
root=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8'))
Q=np.longdouble
pi=np.arccos(Q(-1))
assert np.finfo(Q).nmant>=63,'Use the recorded extended-precision table on systems without an extended NumPy type.'
p,q=np.array([(p,q)for p in range(6)for q in range(-5,6)if p>0 or q>0],int).T
assert len(p)==60
space=np.indices((16,16)).reshape(2,256)
phase=Q(2)*pi*((np.stack([p,q],1)@space)%16)/Q(16)
co=np.cos(phase);si=np.sin(phase)
denom=Q(1)/(p*p+q*q)
def synth(c,perm):
    z=np.hstack((c.real,c.imag)).astype(Q)
    d=2*np.vstack((-si,-co))
    u=z@(np.tile(q*denom,2)[:,None]*d)
    v=z@(np.tile(-p*denom,2)[:,None]*d)
    return np.stack([u,v],axis=2)[:,perm].reshape(len(c),512)
def measure(x,ix):
    u,v=x.reshape(len(x),256,2)[:,ix,:].transpose(2,0,1)
    e=(u*u+v*v).sum(1)
    z=np.zeros(len(x),Q)
    for m in (co,si):
        r=(v@m.T)*p-(u@m.T)*q
        z+=(r*r).sum(1)
    return np.column_stack([e,z/128])
# g(a)=a/2 + a^2/sqrt(2*pi) sum_j (-a^2/2)^j / (j! (2j+1)).
factors=np.array([Q(1)/(Q(math.factorial(j))*(2*j+1))for j in range(48)],Q)
def activate(x):
    # For |x| < 3 the tail from j=48 alternates with decreasing absolute terms.
    # The bound is 9 * 4.5^48 / (sqrt(2*pi) * 48! * 97) before rounding.
    assert x.dtype==Q and np.max(np.abs(x))<Q(3), (x.dtype,np.max(np.abs(x)))
    z=-x*x/2
    value=np.full_like(z,factors[-1])
    for c in factors[-2::-1]:
        value*=z;value+=c
    return x/2+x*x*(value/np.sqrt(2*pi))
def coeff(seed):
    g=np.random.default_rng(seed);cnt=g.integers(8,25,8192)
    use=g.random((8192,60)).argsort(1).argsort(1)<cnt[:,None]
    return use*g.uniform(.25,.75,use.shape)*np.exp(1j*g.uniform(-np.pi,np.pi,use.shape))
def model(d):
    a=root/d['file'];assert sha(a)==d['sha256']
    with np.load(a,allow_pickle=False)as z:
        s=Q(z['unit']);W=[np.asfortranarray(z['w'+str(i)],dtype=Q)for i in range(5)]
        b=[z['b'+str(i)].astype(Q)for i in range(5)]
    def run(x):
        h=x/s;high=Q(0)
        for i in range(4):
            t=h@W[i]+b[i]
            high=max(high,np.max(np.abs(t)));h=activate(t)
        y=(h@W[4]+b[4])*s
        assert y.dtype==Q and np.isfinite(y).all()
        return y,high
    return run
def evaluate(path,tag):
    mapping=dict(A='N1L6',J='N1LE',B='N1LC',G='N1GCP')
    d=read(root/'design.json')[tag]
    perm=np.random.default_rng(d['design']['order']).permutation(256);undo=np.argsort(perm)
    file=path/'margins'/(tag+'.npz')
    meta=read(file.with_suffix('.json'))
    assert sha(file)==meta['file']
    work={}
    with np.load(file,allow_pickle=False)as z:
        for code in mapping:
            flags={}
            for j,m in enumerate('KZ'):
                for row,value in z[code+'_'+m]:
                    assert row==int(row)and value>0
                    flags.setdefault(int(row),[None,None])[j]=float(value)
            for b in range(64):
                i=next(x for x in range(8192*b,8192*(b+1))if x not in flags)
                flags[i]=[None,None]
            work[code]=flags
    rows=np.array(sorted(set.union(*(set(d)for d in work.values()))))
    start=time.monotonic()
    subset=[]
    for b in range(64):
        c=coeff(4876100000+1000*int(tag[1:])+b)
        assert hashlib.sha256(c.tobytes()).hexdigest()==meta['blocks'][b]['sha_draw']
        subset.append(c[rows[rows//8192==b]%8192])
    sampled=np.concatenate(subset)
    assert len(sampled)==len(rows)
    dst=path/'extended';dst.mkdir(exist_ok=True,parents=True)
    for code,k in mapping.items():
        h=model(d['models'][k]);values=[]
        keys=np.array(sorted(work[code]));idx=np.searchsorted(rows,keys)
        assert (rows[idx]==keys).all()
        tops=[]
        for piece in np.array_split(idx,math.ceil(len(idx)/128)):
            v=synth(sampled[piece],perm);out,top=h(v);tops.append(top)
            ratios=(measure(out,undo)/measure(v,undo)-Q(1))*Q(1000000)
            values.append(ratios)
        totals=np.concatenate(values)
        records=[dict(row=int(row),score=[float(v)for v in t],ref=work[code][row])for row,t in zip(keys,totals)]
        summary=dict(tag=tag,fit=code,max_input=float(max(tops)),bits=int(np.finfo(Q).nmant)+1,
              script=sha(Path(__file__)),source=meta['file'],numpy=np.__version__,plan=sha(root/'extended_plan.md'),
              parent=d['models'][k]['sha256'],measurements=records)
        with (dst/(tag+'_'+code+'.json')).open('x')as w:json.dump(summary,w,allow_nan=False)
        print(tag,code,len(records),'top',summary['max_input'],'s',round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':
    for name in ('S02','S03','S04'):evaluate(Path(sys.argv[1]),name)
