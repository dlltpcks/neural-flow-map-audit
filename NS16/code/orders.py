"""Post hoc factorial test of cubics versus the odd tail of single-unit responses.
All actual settings recompute all four hidden layers. Strictly no parameter updates.
"""
from flows import *
import margins as alt
from time import monotonic
def digest(z):
    assert z.dtype==bool
    return hashlib.sha256(np.packbits(z,axis=0).tobytes()).hexdigest()
def edit(m,x,drop):
    h=x/m.s
    for i in range(4):
        v=h@m.W[i]+m.b[i]
        y=nn.gelu(v)
        q=m.q[i];z=v-q
        u=m.a[i][3]*z*z*z
        if drop=='C':
            h=y-u
        else:
            assert drop=='T'
            h=.5*(y+nn.gelu(2*q-v))+m.a[i][1]*z+u
    return (h@m.W[-1]+m.b[-1])*m.s
def second(wb,x,drop):
    # Separate evaluation of derivatives, including use of an explicit third derivative.
    s,layers=wb;z=x/s;r=th.zeros(512,device=dev)
    for w,b in layers[:-1]:
        u=th.addmm(b,z,w);p=r@w+b
        a=th.exp(-.5*p.square())/math.sqrt(2*math.pi);t=u-p
        cub=(a*p*(p.square()-4)/6)*t.pow(3)
        g=alt.g(u)
        if drop=='T':z=g-((g-alt.g(p-t))*.5-(alt.phi(p)+p*a)*t-cub)
        elif drop=='C':z=g-cub
        else:raise ValueError(drop)
        r=alt.g(p)
    return th.addmm(layers[-1][1],z,layers[-1][0])*s
def ss(x):return x.square().sum()
def test(root,tag):
    t=monotonic();d=design[tag];f=Fluid(tag)
    perm=np.random.default_rng(d['design']['order']).permutation(256)
    mat=alt.synth(perm);obs=alt.geometry(perm)
    nets={k:Map(tag,alt.names[k]) for k in 'AJ'}
    alts={k:alt.loadweights(d['models'][alt.names[k]])for k in 'AJ'}
    old=alt.read(root/'margins'/(tag+'.json'))['blocks']
    rows=[]
    for b in range(64):
        seed=4876100000+1000*int(tag[1:])+b
        dg,coeff=alt.sampled(seed)
        assert old[b]['seed']==seed and dg==old[b]['sha_draw']
        inp=draw(seed,8192);x=f.inputs(inp);ref=f.truth(inp)
        x2=coeff@mat;sx=f.metric(x);s2=obs(x2)
        row=dict(b=b,seed=seed,source=dg,step=float(ss(ref-x)),pairs={})
        for label,m in nets.items():
            y={'P':m.run(x),'C':edit(m,x,'C'),'T':edit(m,x,'T'),'CT':m.run(x,dose=0.)}
            q={k:f.metric(v)/sx for k,v in y.items()}
            inc={k:host(v>1)for k,v in q.items()}
            alt_diff={}
            for k in ('C','T'):
                y2=second(alts[label],x2,k);r=obs(y2)/s2
                a=host(r>1)
                alt_diff[k]=dict(hash=digest(a),err=(inc[k]!=a).sum(0).tolist(),
                    peak_ratio=float(th.max(th.abs(q[k]-r))),dy=float(ss(y2-y[k])))
            loc,_=m.local(x)
            u=y['C']-y['P'];w=y['T']-y['P'];v=y['CT']-y['P']
            raw={'C':ss(u),'T':ss(w),'CT':ss(v),'mix':ss(v-u-w),'Tnear':ss(u-v),
                 'DerrC':ss(u+loc),'DerrCT':ss(v+loc),'D':ss(loc)}
            for k,z in y.items():raw['mse_'+k]=ss(z-ref)
            vals=host(th.stack(list(raw.values())))
            assert np.isfinite(vals).all() and np.min(vals)>=0
            fields=dict(norms=dict(zip(raw,vals.tolist())),masks={k:digest(z)for k,z in inc.items()},
                        counts={k:z.sum(0).tolist()for k,z in inc.items()},recheck=alt_diff)
            for k,n in [('C','CT'),('T','P'),('CT','P'),('C','P'),('T','CT')]:
                fields[k+'_'+n]=[(inc[k]&~inc[n]).sum(0).tolist(),(~inc[k]&inc[n]).sum(0).tolist()]
            for k,suffix in [('P',''),('CT','0')]:
                target=old[b]['choices'][label+suffix]
                assert target['digest']==fields['masks'][k] and target['counts']==fields['counts'][k]
            row['pairs'][label]=fields
            del y,q,loc,_,y2,u,v,w
        rows.append(row)
        if (b+1)%8==0:print(tag,b+1,'seconds',round(monotonic()-t,2),flush=True)
    save(root/'orders',tag,dict(tag=tag,records=rows,stamp=stamp(),alternative=sha(home/'margins.py'),
                plan=sha(home/'orders_plan.md')))
if __name__=='__main__':
    for tag in design:test(Path(sys.argv[1]),tag)
