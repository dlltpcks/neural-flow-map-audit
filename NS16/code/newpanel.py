"""Fresh i.i.d. fields defined in replication_plan.md; RK4 reference evaluated on every field.
Reading archived evaluation statistics is unnecessary. A single block may be replayed at a time.
"""
from couplings import Cuts
from flows import *
def record(tag,n,models,f):
    seed=4876100000+1000*int(tag[1:])+n
    c=draw(seed,8192)
    x=f.inputs(c);y=f.truth(c)
    base=f.metric(x);shift=sq(y-x).sum()
    refchg=f.metric(y)/base-1
    assert (refchg<0).all()
    fields={};diag={}
    def grade(key,z,filter=False):
        energy=f.metric(z)
        gain=energy>base
        projection=z@f.V.T
        fields[key]=gain
        projected=sq(projection)>base[:,0]
        out=sq(z-y).sum()
        d=dict(n=host(gain.sum(0)).tolist(),Kh=int(projected.sum()),err=float(out),P=float(th.sqrt(out/shift)))
        if filter:
            sub=projection@f.V
            d['pr_err']=float(sq(sub-y).sum());d['Ppr']=math.sqrt(d['pr_err']/float(shift))
        diag[key]=d
    for key,(m,cuts,sel) in models.items():
        raw=m.run(x)
        grade(key,raw,n<2)
        if key!='N1LC':
            for r in [0,2]:
                q=m.run(x,dose=r)
                grade(key+'_'+str(r),q)
        cap=th.sqrt((base/f.metric(raw)).min(1).values)
        scale=th.where(cap<=1.,(1.-1e-12)*cap,th.ones_like(cap))
        grade(key+'_cap',raw*scale[:,None])
        assert not fields[key+'_cap'].any()
        if n<2:
            grade(key+'_learned',cuts.filter(x,sel)[0],True)
            physical=ij[zeros_of_physics()]
            grade(key+'_physical',cuts.filter(x,physical)[0],True)
            grade(key+'_terminal',cuts.terminal(x,raw,sel),True)
    def cells(a,b):
        i=fields[a];j=fields[b]
        return host(th.stack([(~i&~j).sum(0),(i&~j).sum(0),(~i&j).sum(0),(i&j).sum(0)])).tolist()
    combos={k:cells('N1L6',k)for k in ['N1LE','N1LC','N1GCP']}
    return dict(n=len(c),block=n,seed=seed,denom=float(shift),sim_max=host(refchg.max(0).values).tolist(),
                sha_draw=hashlib.sha256(c.tobytes()).hexdigest(),table=diag,discord=combos)
def calc_p(only_A,only_J):
    r=int(only_A+only_J);h=int(min(only_A,only_J))
    if r==0:return 1.
    return min(1.,2*sum(math.comb(r,j) for j in range(h+1))/2**r) if r<=1000 else None
def combine(rows,tag):
    keys=rows[0]['table']
    assert len(rows)==64 and [r['block']for r in rows]==list(range(64))
    out={};mask={}
    for k in keys:
        subset=[r for r in rows if k in r['table']]
        list_z=[r['table'][k]for r in subset]
        vals=np.array([z['err']for z in list_z])
        name=sum(r['n']for r in subset)
        out[k]=dict(size=name,n=np.sum([z['n']for z in list_z],0).tolist(),projectedK=sum(z['Kh'] for z in list_z),
                    P=math.sqrt(vals.sum()/sum(r['denom']for r in subset)))
        if 'Ppr' in list_z[0]:
            def field(fld):
                return math.sqrt(sum(z[fld]for z in list_z[:2])/sum(r['denom']for r in subset[:2]))
            mask[k]=dict(n=16384,P=field('err'),Ppr=field('pr_err'),signs=np.sum([z['n']for z in list_z[:2]],0).tolist())
    cells={k:np.sum([r['discord'][k]for r in rows],0) for k in rows[0]['discord']}
    AJ=cells['N1LE']; n=8192*64
    scores={k:[q.tolist()for q in v] for k,v in cells.items()}
    p=[calc_p(AJ[1,j],AJ[2,j])for j in [0,1]]
    # Conditional paired intervals via 10k block resamples, no pooling across trained pairs.
    g=np.random.default_rng(4987163000+int(tag[1:]))
    index=g.integers(0,64,(10000,64))
    fd=np.stack([np.array(r['discord']['N1LE'])[2]-np.array(r['discord']['N1LE'])[1]for r in rows])
    rates=np.quantile(fd[index].sum(1)*(1e6/n),[.025,.975],axis=0)
    err=np.array([[r['table'][k]['err']for k in ('N1L6','N1LE')]for r in rows])
    mat=err[index].sum(1);ci=np.quantile(np.sqrt(mat[:,1]/mat[:,0]),[.025,.975])
    return dict(table=out,N=n,cells=scores,paired_p=p,mask=mask,rate_diff_per_M_ci=rates.T.tolist(),
                ratio_ci=ci.tolist(),max_ref=np.max([r['sim_max']for r in rows],0).tolist())
def run(tag,folder):
    f=Fluid(tag);rec={}
    for k in design[tag]['models']:
        m=Map(tag,k);c=Cuts(f,m)
        rec[k]=(m,c,ij[c.ranked()[0]])
    st=stamp();dest=Path(folder)/'replication'/tag
    import time
    t=time.monotonic()
    for i in range(64):
        name='b%02d'%i
        file=dest/(name+'.json')
        if file.exists():
            v=json.loads(file.read_text())
            assert v['tag']==tag and v['identity']==st and v['block']==i
            continue
        q=record(tag,i,rec,f);q.update(identity=st,tag=tag)
        save(dest,name,q)
        if i<2 or (i+1)%8==0:print('new',tag,i+1,round(time.monotonic()-t,2),'s',flush=True)
    vals=[json.loads((dest/('b%02d.json'%j)).read_text()) for j in range(64)]
    verdict=combine(vals,tag)
    print(tag,'new i.i.d.',verdict['table']['N1L6'],verdict['table']['N1LE'],verdict['cells']['N1LE'],flush=True)
    if not (dest/'total.json').exists():save(dest,'total',verdict)
    assert verdict==json.loads((dest/'total.json').read_text())
if __name__=='__main__':
    for t in sys.argv[2:] or list(design):run(t,sys.argv[1])
